# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import bisect
import contextlib
import io
import threading
import time
import warnings
from contextlib import contextmanager, suppress
from functools import lru_cache
from typing import Any, ClassVar, NamedTuple

import numpy as np
import numpy.typing as npt

from vllm.logger import init_logger
from vllm.multimodal.video_codec.motion import (
    DECODED_MOTION,
    GRID,
    MOTION_REQUESTED,
    NVDEC_MB,
    NVDEC_MV_CODECS,
    CodecMotion,
    MacroblockStats,
    frame_number_scan,
    macroblock_unit_stats,
    sample_windows,
    scores_from_stats,
)
from vllm.utils.mem_constants import MiB_bytes

from .base import (
    PYNVVIDEOCODEC_DEFAULT_HW_DECODERS,
    VideoSourceMetadata,
    VideoTargetMetadata,
    charge_sampled_frames,
    check_frame_pixel_limit,
)

logger = init_logger(__name__)

# SimpleDecoder warns about every source buffer over 8 MiB that it copies into
# native memory; decoding from that copy is intended here.
warnings.filterwarnings(
    "ignore", message="SimpleDecoder: in-memory buffer", category=UserWarning
)


def decode_pynvvideocodec(
    loader_cls,
    data: bytes,
    target: VideoTargetMetadata,
    sampling_kwargs: dict,
    *,
    hw_decoders: int = PYNVVIDEOCODEC_DEFAULT_HW_DECODERS,
    max_width: int | None = None,
    max_height: int | None = None,
    keyframe_sampling: str | None = None,
) -> tuple[npt.NDArray, VideoSourceMetadata, list[int], list[int]]:
    max_width, max_height = validate_pynvvideocodec_max_dimensions(
        max_width, max_height
    )
    if keyframe_sampling not in KEYFRAME_SAMPLING_MODES:
        raise ValueError(
            "keyframe_sampling must be None, 'nearest' or 'nearest_partial'"
        )
    PyNvVideoCodecVideoBackendMixin._configure_decoder_slots(hw_decoders)
    return PyNvVideoCodecVideoBackendMixin.decode_frames_pynvvideocodec(
        loader_cls,
        data,
        target,
        max_width=max_width,
        max_height=max_height,
        keyframe_sampling=keyframe_sampling,
        **sampling_kwargs,
    )


class PyNvVideoCodecSourceMetadata(NamedTuple):
    """Metadata needed before GPU video decode."""

    source: VideoSourceMetadata
    width: int
    height: int
    key_frame_indices: tuple[int, ...] = ()
    codec: str = ""


# Per-decoder baseline reserved for persistent PyNvVideoCodec surfaces.
PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES = 128 * MiB_bytes
PYNVVIDEOCODEC_DECODER_CACHE_SIZE = 2
# Bound native frame surfaces retained by each batch decode call.
PYNVVIDEOCODEC_DECODE_BATCH_SIZE = 32
# Per-API-server CUDA context and driver allocation, measured with
# PyNvVideoCodec 2.0.4 on H100.
PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES = int(1.8 * 1024 * MiB_bytes)
# Peak GPU memory multiplier for the pool lease during PyNvVideoCodec decode.
# Inside _decode_to_pinned_host, up to three batch-sized GPU allocations are
# simultaneously live: (1) native decoded frames held via DLPack wrappers,
# (2) the torch.stack result, and (3) the contiguous NHWC tensor produced by
# permute().contiguous() when the decoder outputs NCHW. Accounting for only
# one batch allows requests to pass admission while real transient usage
# exceeds the pool budget.
_PYNVVC_LEASE_MULTIPLIER = 3


def validate_pynvvideocodec_hw_decoders(hw_decoders: object) -> int:
    if (
        isinstance(hw_decoders, bool)
        or not isinstance(hw_decoders, int)
        or hw_decoders < 1
    ):
        raise ValueError("hw_decoders must be a positive integer")
    return hw_decoders


def validate_pynvvideocodec_max_dimensions(
    max_width: object,
    max_height: object,
) -> tuple[int | None, int | None]:
    if max_width is None and max_height is None:
        return None, None
    if max_width is None or max_height is None:
        raise ValueError("max_width and max_height must be set together")
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 1:
        raise ValueError("max_width must be a positive integer")
    if (
        isinstance(max_height, bool)
        or not isinstance(max_height, int)
        or max_height < 1
    ):
        raise ValueError("max_height must be a positive integer")
    return max_width, max_height


def get_pynvvideocodec_decoder_gpu_memory_bytes(
    max_width: object,
    max_height: object,
) -> int:
    max_width, max_height = validate_pynvvideocodec_max_dimensions(
        max_width, max_height
    )
    if max_width is None or max_height is None:
        return PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES

    configured_surface_bytes = _decoder_surface_bytes(max_width, max_height)
    return max(PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES, configured_surface_bytes)


def _decoder_surface_bytes(width: int, height: int) -> int:
    return width * height * 3 * PYNVVIDEOCODEC_DECODER_CACHE_SIZE


# Distinct (device, codec, chroma format, bit depth) combinations; real deployments
# see a handful, so this bound only guards against unbounded growth.
PYNVVIDEOCODEC_DECODER_CAPS_CACHE_SIZE = 64


@lru_cache(maxsize=PYNVVIDEOCODEC_DECODER_CAPS_CACHE_SIZE)
def _get_decoder_caps(
    nvc, device_index: int, codec, chroma_format, bit_depth: int
) -> dict[str, Any]:
    """`nvc.GetDecoderCaps`, cached per device and stream format.

    Each call takes ~180 ms and holds the GIL, which stalls every other request in
    the API process; the result only depends on these arguments. Callers must not
    mutate the returned dict.
    """
    return nvc.GetDecoderCaps(device_index, codec, chroma_format, bit_depth)


def _sample_nearest_keyframes(
    uniform_indices: list[int],
    key_frame_indices: tuple[int, ...],
    total_frames: int,
) -> list[int]:
    """Snap uniform sample indices to the nearest keyframes.

    Keyframes decode without walking their GOP. The result stays distinct and
    chronological; the uniform indices are returned unchanged when there are
    fewer usable keyframes than targets.
    """
    keyframes = sorted(
        {index for index in key_frame_indices if 0 <= index < total_frames}
    )
    count = len(uniform_indices)
    if count == 0 or len(keyframes) < count:
        return uniform_indices

    costs: list[float] = [
        (keyframe - uniform_indices[0]) ** 2 for keyframe in keyframes
    ]
    predecessors: list[list[int]] = []
    for target in uniform_indices[1:]:
        next_costs = [float("inf")] * len(keyframes)
        previous = [-1] * len(keyframes)
        best_cost = float("inf")
        best_index = -1
        for index, keyframe in enumerate(keyframes):
            if index and costs[index - 1] < best_cost:
                best_cost = costs[index - 1]
                best_index = index - 1
            if best_index >= 0:
                next_costs[index] = best_cost + (keyframe - target) ** 2
                previous[index] = best_index
        costs = next_costs
        predecessors.append(previous)

    final_index = min(range(len(keyframes)), key=lambda index: costs[index])
    sampled = [keyframes[final_index]]
    for previous in reversed(predecessors):
        final_index = previous[final_index]
        sampled.append(keyframes[final_index])
    sampled.reverse()
    return sampled


def _sample_partial_keyframes(
    uniform_indices: list[int],
    key_frame_indices: tuple[int, ...],
    total_frames: int,
) -> list[int]:
    """Snap each uniform sample index to its nearest keyframe when that
    keyframe lies within half a sample interval; keep the others.

    Unlike `_sample_nearest_keyframes` this never falls back wholesale: a video
    with fewer keyframes than samples still has the samples that sit near a
    keyframe decoded without walking a GOP. Each sample's snapping range is its
    own half-interval, so the result stays distinct and chronological.
    """
    keyframes = sorted(
        {index for index in key_frame_indices if 0 <= index < total_frames}
    )
    count = len(uniform_indices)
    if count == 0 or not keyframes:
        return uniform_indices
    if count > 1:
        half = (uniform_indices[-1] - uniform_indices[0]) / (count - 1) / 2
    else:
        half = total_frames / 2
    sampled: list[int] = []
    for target in uniform_indices:
        pos = bisect.bisect_left(keyframes, target)
        best = None
        for cand in keyframes[max(pos - 1, 0) : pos + 1]:
            if abs(cand - target) <= half and (
                best is None or abs(cand - target) < abs(best - target)
            ):
                best = cand
        previous = sampled[-1] if sampled else -1
        sampled.append(best if best is not None and best > previous else target)
    return sampled


KEYFRAME_SAMPLING_MODES = (None, "nearest", "nearest_partial")


def _pynvvideocodec_exception_types(nvc) -> tuple[type[Exception], ...]:
    return tuple(
        exception_type
        for name in dir(nvc)
        if name.startswith("PyNvVCException")
        and isinstance((exception_type := getattr(nvc, name)), type)
        and issubclass(exception_type, Exception)
    )


# Raw decode-statistics buffer of PyNvVideoCodec 3.0: a 32-byte header (codec,
# macroblock count, payload bytes as little-endian uint32) and 12 bytes per
# macroblock. Checked against `ParseDecodeStats` on the first frame of every
# video; `ParseDecodeStats` (about 3x slower) is used when it does not match.
_RAW_STATS_HEADER = 32
_RAW_STATS_DTYPE = np.dtype(
    [
        ("qp", "u1"),
        ("type", "u1"),
        ("pad", "<u2"),
        ("mv0_x", "<i2"),
        ("mv0_y", "<i2"),
        ("mv1_x", "<i2"),
        ("mv1_y", "<i2"),
    ]
)


def _raw_macroblock_stats(frame) -> MacroblockStats | None:
    # The list spans the buffer allocated for the decoder's maximum size;
    # convert only the header and this frame's payload.
    buf = frame.getRawDecodeStats()
    if len(buf) < _RAW_STATS_HEADER:
        return None
    _, n, nbytes = np.frombuffer(bytes(buf[:12]), "<u4").tolist()
    if nbytes != n * _RAW_STATS_DTYPE.itemsize or len(buf) < _RAW_STATS_HEADER + nbytes:
        return None
    payload = bytes(buf[_RAW_STATS_HEADER : _RAW_STATS_HEADER + nbytes])
    rec = np.frombuffer(payload, _RAW_STATS_DTYPE)
    return MacroblockStats(
        (rec["type"] >> 1) & 3, rec["mv0_x"], rec["mv0_y"], rec["mv1_x"], rec["mv1_y"]
    )


def _macroblock_stats(frame, use_raw: bool | None) -> tuple[MacroblockStats, bool]:
    """A decoded frame's macroblock statistics, and whether the raw buffer
    can be used for the next frames (`use_raw` None: check it on this one)."""
    if use_raw:
        mb = _raw_macroblock_stats(frame)
        if mb is not None:
            return mb, True
    parsed = MacroblockStats.from_parsed(frame.ParseDecodeStats())
    if use_raw is None:
        raw = _raw_macroblock_stats(frame)
        use_raw = raw is not None and all(
            np.array_equal(getattr(raw, k), getattr(parsed, k))
            for k in ("cu_type", "mv0_x", "mv0_y", "mv1_x", "mv1_y")
        )
    return parsed, bool(use_raw)


def _pynvvc_frames_to_nhwc(frames):
    """Return a stacked PyNvVideoCodec frame batch as contiguous NHWC."""
    if frames.shape[-1] != 3 and frames.shape[-3] == 3:
        frames = frames.permute(0, 2, 3, 1)
    return frames.contiguous()


class PyNvVideoCodecDecoderSlot:
    """A retained PyNv decoder slot and its CUDA stream.

    The decoder is reused across requests: `reconfigure_decoder` repoints the
    existing decoder at each new source instead of paying a fresh
    `SimpleDecoder` construction per request. Construction (CUVID parser +
    decoder + surface-pool allocation) is the dominant per-request cost, so
    reconfiguring is far cheaper. Decoder dimensions are bounded at construction
    so resolution changes do not replace its native frame pool. A single decoder
    serves both metadata (`len`/`get_stream_metadata`) and frame decode -- no
    separate metadata decoder.
    """

    def __init__(self, stream) -> None:
        self.stream = stream
        self.decoder = None
        self.source: bytes | None = None
        self.max_width = 0
        self.max_height = 0
        self.decode_stats = False

    def invalidate(self) -> None:
        decoder = self.decoder
        self.decoder = None
        self.source = None
        self.max_width = 0
        self.max_height = 0
        self.decode_stats = False
        if decoder is not None:
            with suppress(Exception):
                decoder.stop()

    def reset(self) -> None:
        """Rebuild this slot after draining only its CUDA stream."""
        with suppress(Exception):
            self.stream.synchronize()
        self.invalidate()

    def recover(self) -> None:
        """Release decoder resources and drain work after a failed request."""
        self.reset()

        with suppress(Exception):
            import torch

            with torch.accelerator.device_index(self.stream.device.index):
                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()

    def _construct(
        self,
        source: bytes,
        nvc,
        device_index: int,
        max_width: int,
        max_height: int,
        decode_stats: bool = False,
    ) -> None:
        # PyNvVideoCodec 3.0 attaches stale or neighbouring frames' decode
        # statistics to frames decoded on a non-default CUDA stream; a decoder
        # that returns statistics decodes on the default stream.
        cuda_stream = 0 if decode_stats else self.stream.cuda_stream
        kwargs = {"enableDecodeStats": True} if decode_stats else {}
        decoder = nvc.SimpleDecoder(
            source,
            output_color_type=nvc.OutputColorType.RGB,
            use_device_memory=True,
            need_scanned_stream_metadata=True,
            gpu_id=device_index,
            cuda_stream=cuda_stream,
            decoder_cache_size=PYNVVIDEOCODEC_DECODER_CACHE_SIZE,
            max_width=max_width,
            max_height=max_height,
            **kwargs,
        )
        self.decoder = decoder
        self.source = source
        self.max_width = max_width
        self.max_height = max_height
        self.decode_stats = decode_stats

    def get_decoder(
        self,
        source: bytes,
        nvc,
        device_index: int,
        max_width: int,
        max_height: int,
        decode_stats: bool = False,
        exact_size: bool = False,
    ):
        """The slot's decoder pointed at `source`. With `decode_stats`, the
        decoder also returns NVDEC decode statistics (motion vectors) with
        every frame; a decoder built without them is replaced.

        With `exact_size` the decoder is rebuilt unless its maximum size is
        exactly `max_width` x `max_height`. Statistics decoders read frames at
        the video's own size: PyNvVideoCodec sizes each frame's statistics
        buffer for the decoder's maximum dimensions, and reading it costs time
        in proportion (5x for a 720p video in a 2688 x 1920 decoder)."""
        if self.decoder is not None and (
            self.decode_stats != decode_stats
            or (
                exact_size
                and (max_width, max_height) != (self.max_width, self.max_height)
            )
        ):
            self.reset()
        if self.decoder is None:
            self._construct(
                source, nvc, device_index, max_width, max_height, decode_stats
            )
        elif self.source != source:
            # A statistics decoder read only for metadata is reconfigured
            # whatever its size; the motion decode then asks for `exact_size`.
            grow = max_width > self.max_width or max_height > self.max_height
            if grow and not (decode_stats and not exact_size):
                self.reset()
                self._construct(
                    source, nvc, device_index, max_width, max_height, decode_stats
                )
            else:
                try:
                    self.decoder.reconfigure_decoder(source)
                    self.source = source
                except Exception:
                    # reconfigure unsupported/unsafe for this source -> rebuild.
                    self.reset()
                    self._construct(
                        source, nvc, device_index, max_width, max_height, decode_stats
                    )
        return self.decoder


class _PyNvDecoderPool:
    """Process-wide singleton managing PyNvVideoCodec decoder slot state.

    Prevents subclass counter shadowing (GHSA-j682-9xp5-rrf3) by storing
    all mutable pool state in a single module-level instance rather than
    in ClassVar attributes that get shadowed by Python's augmented
    assignment semantics on subclasses.
    """

    def __init__(self) -> None:
        self.slots: list[PyNvVideoCodecDecoderSlot] = []
        self.active: int = 0
        self.cond: threading.Condition = threading.Condition()
        self.max_slots: int | None = None

    def configure(self, hw_decoders: int) -> None:
        with self.cond:
            if self.max_slots is None:
                self.max_slots = hw_decoders
            elif self.max_slots != hw_decoders:
                raise RuntimeError(
                    "PyNvVideoCodec decoder count is already configured as "
                    f"{self.max_slots}, got {hw_decoders}"
                )


_pynv_decoder_pool = _PyNvDecoderPool()


class PyNvVideoCodecVideoBackendMixin:
    """PyNvVideoCodec utilities for GPU-backed frame decode."""

    _DEVICE_INDEX: ClassVar[int] = 0

    @classmethod
    def _create_decoder_slot(cls) -> PyNvVideoCodecDecoderSlot:
        import torch

        return PyNvVideoCodecDecoderSlot(torch.cuda.Stream(device=cls._DEVICE_INDEX))

    @classmethod
    def _configure_decoder_slots(cls, hw_decoders: object) -> None:
        hw_decoders = validate_pynvvideocodec_hw_decoders(hw_decoders)
        _pynv_decoder_pool.configure(hw_decoders)

    @staticmethod
    @contextmanager
    def _torch_stream_context(stream):
        import torch

        torch.accelerator.set_device_index(stream.device.index)
        previous_stream = torch.accelerator.current_stream()
        torch.accelerator.set_stream(stream)
        try:
            yield
        finally:
            torch.accelerator.set_stream(previous_stream)

    @classmethod
    @contextmanager
    def _borrow_decoder_slot(cls):
        pool = _pynv_decoder_pool
        create_slot = False
        with pool.cond:
            if pool.max_slots is None:
                raise RuntimeError("PyNvVideoCodec decoder slots are not configured")
            while True:
                if pool.slots:
                    slot = pool.slots.pop()
                    break
                if pool.active < pool.max_slots:
                    pool.active += 1
                    create_slot = True
                    break
                pool.cond.wait()

        if create_slot:
            try:
                slot = cls._create_decoder_slot()
            except Exception:
                with pool.cond:
                    pool.active -= 1
                    pool.cond.notify()
                raise

        borrow_succeeded = False
        try:
            yield slot
            borrow_succeeded = True
        finally:
            if not borrow_succeeded:
                slot.recover()
            with pool.cond:
                if borrow_succeeded:
                    pool.slots.append(slot)
                else:
                    pool.active -= 1
                pool.cond.notify()

    @staticmethod
    def _metadata_value(metadata, *names: str, default=None):
        for name in names:
            value = getattr(metadata, name, None)
            if value is not None:
                return value
        return default

    @classmethod
    def _validate_decoder_caps(
        cls,
        data: bytes,
        nvc,
        max_width: int | None = None,
        max_height: int | None = None,
    ) -> tuple[int, int]:
        demuxer = nvc.CreateDemuxer(io.BytesIO(data).readinto)
        width = demuxer.Width()
        height = demuxer.Height()
        caps = _get_decoder_caps(
            nvc,
            cls._DEVICE_INDEX,
            demuxer.GetNvCodecId(),
            demuxer.ChromaFormat(),
            demuxer.BitDepth(),
        )
        width_min = int(caps["width_min"])
        width_max = int(caps["width_max"])
        height_min = int(caps["height_min"])
        height_max = int(caps["height_max"])
        mb_num_max = int(caps["mb_num_max"])
        macroblock_count = ((width + 15) // 16) * ((height + 15) // 16)
        if (
            not caps["supported"]
            or width < width_min
            or width > width_max
            or height < height_min
            or height > height_max
            or macroblock_count > mb_num_max
        ):
            raise ValueError("Invalid or unsupported video file.")

        if max_width is None or max_height is None:
            max_dimension = max(width, height)
            orientation_mb_count = ((max_dimension + 15) // 16) ** 2
            if (
                max_dimension <= width_max
                and max_dimension <= height_max
                and orientation_mb_count <= mb_num_max
                and _decoder_surface_bytes(max_dimension, max_dimension)
                <= PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES
            ):
                return max_dimension, max_dimension
            return width, height

        decoder_max_width = min(max_width, width_max)
        decoder_max_height = min(max_height, height_max)
        decoder_mb_count = ((decoder_max_width + 15) // 16) * (
            (decoder_max_height + 15) // 16
        )
        if decoder_mb_count > mb_num_max:
            decoder_max_width = width
            decoder_max_height = height
        if width > decoder_max_width or height > decoder_max_height:
            raise ValueError("Invalid or unsupported video file.")
        return decoder_max_width, decoder_max_height

    @classmethod
    def _read_source_metadata(
        cls,
        data: bytes,
        nvc,
        max_width: int,
        max_height: int,
        *,
        include_keyframes: bool = False,
        decode_stats: bool = False,
    ) -> PyNvVideoCodecSourceMetadata:
        with cls._borrow_decoder_slot() as decoder_slot:
            with cls._torch_stream_context(decoder_slot.stream):
                decoder = decoder_slot.get_decoder(
                    data,
                    nvc,
                    device_index=cls._DEVICE_INDEX,
                    max_width=max_width,
                    max_height=max_height,
                    decode_stats=decode_stats,
                )
                key_frame_indices: tuple[int, ...] = ()
                codec = ""
                try:
                    metadata = decoder.get_stream_metadata()
                    total_frames_num = len(decoder)
                    # Only scan the entire stream if finding keyframes.
                    if include_keyframes:
                        scanned = decoder.get_scanned_stream_metadata()
                        key_frame_indices = tuple(
                            int(index)
                            for index in cls._metadata_value(
                                scanned, "key_frame_indices", default=()
                            )
                        )
                        codec = str(
                            cls._metadata_value(scanned, "codec_name", default="")
                        )
                finally:
                    del decoder
            width = int(cls._metadata_value(metadata, "width", default=0))
            height = int(cls._metadata_value(metadata, "height", default=0))
            original_fps = float(
                cls._metadata_value(
                    metadata,
                    "average_fps",
                    "avg_frame_rate",
                    "frame_rate",
                    "frameRate",
                    default=0.0,
                )
            )
            duration = float(
                cls._metadata_value(metadata, "duration", default=0.0)
                or (total_frames_num / original_fps if original_fps > 0 else 0.0)
            )
            if total_frames_num <= 0:
                raise ValueError("Could not determine video frame count")
            if width <= 0 or height <= 0:
                raise ValueError("Could not determine video dimensions")
            return PyNvVideoCodecSourceMetadata(
                source=VideoSourceMetadata(total_frames_num, original_fps, duration),
                width=width,
                height=height,
                key_frame_indices=key_frame_indices,
                codec=codec,
            )

    @classmethod
    def _decode_to_pinned_host(
        cls,
        data: bytes,
        frame_idx: list[int],
        nvc,
        max_width: int,
        max_height: int,
    ) -> npt.NDArray:
        import torch

        if not frame_idx:
            return np.empty((0,), dtype=np.uint8)

        with cls._borrow_decoder_slot() as decoder_slot:
            stream = decoder_slot.stream
            with cls._torch_stream_context(stream):
                decoder = decoder_slot.get_decoder(
                    data,
                    nvc,
                    device_index=cls._DEVICE_INDEX,
                    max_width=max_width,
                    max_height=max_height,
                )
                host_frames = None
                decoded_count = 0
                for start in range(0, len(frame_idx), PYNVVIDEOCODEC_DECODE_BATCH_SIZE):
                    chunk_indices = frame_idx[
                        start : start + PYNVVIDEOCODEC_DECODE_BATCH_SIZE
                    ]
                    invalid_video = False
                    try:
                        decoded_frames = decoder.get_batch_frames_by_index(
                            chunk_indices
                        )
                    except Exception as exc:
                        decoder = None
                        if not isinstance(
                            exc,
                            _pynvvideocodec_exception_types(nvc) + (IndexError,),
                        ):
                            raise
                        invalid_video = True
                    if invalid_video:
                        raise ValueError("Invalid or unsupported video file.")

                    torch_frames = [
                        torch.from_dlpack(frame) for frame in decoded_frames
                    ]
                    if not torch_frames:
                        stream.synchronize()
                        break
                    device_frames = _pynvvc_frames_to_nhwc(torch.stack(torch_frames))
                    if device_frames.ndim != 4:
                        raise ValueError(
                            "PyNvVideoCodec returned frames with unexpected shape "
                            f"{tuple(device_frames.shape)}"
                        )
                    if host_frames is None:
                        host_frames = torch.empty(
                            (len(frame_idx), *device_frames.shape[1:]),
                            dtype=device_frames.dtype,
                            device="cpu",
                            pin_memory=True,
                        )
                    elif tuple(device_frames.shape[1:]) != tuple(host_frames.shape[1:]):
                        raise ValueError(
                            "PyNvVideoCodec returned frames with inconsistent shapes"
                        )

                    next_count = decoded_count + len(device_frames)
                    host_frames[decoded_count:next_count].copy_(
                        device_frames, non_blocking=True
                    )
                    stream.synchronize()
                    decoded_count = next_count
                    del decoded_frames, torch_frames, device_frames

                    if decoded_count < start + len(chunk_indices):
                        break

                if decoded_count < len(frame_idx):
                    logger.warning(
                        "pynvvideocodec video loading: expected %d frames but got %d.",
                        len(frame_idx),
                        decoded_count,
                    )
                if host_frames is None:
                    return np.empty((0,), dtype=np.uint8)
                return host_frames[:decoded_count].numpy()

    @classmethod
    def _decode_with_motion(
        cls,
        data: bytes,
        frame_idx: list[int],
        nvc,
        max_width: int,
        max_height: int,
        gpu_source: PyNvVideoCodecSourceMetadata,
        keyframe_aligned: bool = False,
    ) -> tuple[npt.NDArray, CodecMotion]:
        """Decode the sampled frames and read their motion from the same
        decode: NVDEC returns each frame's macroblock vectors with its pixels
        (decode statistics). A sampled frame is scored from its own vectors and
        those of the frames just before it (`sample_windows`); NVDEC decodes
        those frames anyway as references, and only the sampled frames are
        copied to the host."""
        import torch

        t0 = time.perf_counter()
        total = gpu_source.source.total_frames_num
        width, height = gpu_source.width, gpu_source.height
        scan = frame_number_scan(
            gpu_source.codec, width, height, total, gpu_source.key_frame_indices
        )
        idx = [min(max(int(i), 0), total - 1) for i in frame_idx]
        windows = sample_windows(idx, scan, keyframe_lookahead_only=keyframe_aligned)
        need = sorted({j for w in windows for j in w.frames} | set(idx))
        rows: dict[int, list[int]] = {}
        for k, i in enumerate(idx):
            rows.setdefault(i, []).append(k)
        stats: dict[int, npt.NDArray[np.float64] | None] = {}
        decoded: set[int] = set()
        use_raw: bool | None = None

        with cls._borrow_decoder_slot() as decoder_slot:
            stream = decoder_slot.stream
            with cls._torch_stream_context(stream):
                # Sized to this video: see `get_decoder`.
                decoder = decoder_slot.get_decoder(
                    data,
                    nvc,
                    device_index=cls._DEVICE_INDEX,
                    max_width=min(max_width, -(-width // NVDEC_MB) * NVDEC_MB),
                    max_height=min(max_height, -(-height // NVDEC_MB) * NVDEC_MB),
                    decode_stats=True,
                    exact_size=True,
                )
                host_frames = None
                for start in range(0, len(need), PYNVVIDEOCODEC_DECODE_BATCH_SIZE):
                    chunk = need[start : start + PYNVVIDEOCODEC_DECODE_BATCH_SIZE]
                    invalid_video = False
                    try:
                        frames = decoder.get_batch_frames_by_index(chunk)
                    except Exception as exc:
                        if not isinstance(
                            exc,
                            _pynvvideocodec_exception_types(nvc) + (IndexError,),
                        ):
                            raise
                        invalid_video = True
                    if invalid_video:
                        raise ValueError("Invalid or unsupported video file.")
                    # This decoder runs on the default stream (see `_construct`).
                    torch.cuda.default_stream(stream.device).synchronize()
                    for j, frame in zip(chunk, frames):
                        mb, use_raw = _macroblock_stats(frame, use_raw)
                        stats[j] = macroblock_unit_stats(mb, height, width, *GRID)
                        decoded.add(j)
                    keep = [p for p, j in enumerate(chunk[: len(frames)]) if j in rows]
                    if keep:
                        device_frames = _pynvvc_frames_to_nhwc(
                            torch.stack([torch.from_dlpack(frames[p]) for p in keep])
                        )
                        if device_frames.ndim != 4:
                            raise ValueError(
                                "PyNvVideoCodec returned frames with unexpected "
                                f"shape {tuple(device_frames.shape)}"
                            )
                        if host_frames is None:
                            host_frames = torch.empty(
                                (len(idx), *device_frames.shape[1:]),
                                dtype=device_frames.dtype,
                                device="cpu",
                                pin_memory=True,
                            )
                        for q, p in enumerate(keep):
                            for k in rows[chunk[p]]:
                                host_frames[k].copy_(
                                    device_frames[q], non_blocking=True
                                )
                        del device_frames
                    stream.synchronize()
                    del frames
                    if len(decoded) < start + len(chunk):
                        break

        t_decode = time.perf_counter()
        # The sampled frames decoded before the first missing one.
        valid = 0
        while valid < len(idx) and idx[valid] in decoded:
            valid += 1
        if valid < len(idx):
            logger.warning(
                "pynvvideocodec video loading: expected %d frames but got %d.",
                len(idx),
                valid,
            )
        frames_out = (
            np.empty((0,), dtype=np.uint8)
            if host_frames is None
            else host_frames[:valid].numpy()
        )
        if len(decoded) < len(need):
            motion = CodecMotion(
                "error",
                codec=scan.codec,
                reason=f"decoded {len(decoded)} of {len(need)} frames",
                num_frames=total,
            )
            return frames_out, motion
        scores, no_motion = scores_from_stats(windows, stats, height, width)
        motion = CodecMotion(
            "ok",
            codec=scan.codec,
            frames_indices=[int(i) for i in frame_idx],
            frame_scores=scores,
            keyframes=scan.keyframe_frames(),
            num_frames=total,
            no_motion=no_motion,
            timing_ms={
                "decode": (t_decode - t0) * 1e3,
                "score": (time.perf_counter() - t_decode) * 1e3,
                "decoded_frames": float(len(need)),
            },
        )
        return frames_out, motion

    @classmethod
    def decode_frames_pynvvideocodec(
        cls,
        loader_cls,
        data: bytes,
        target: VideoTargetMetadata,
        max_width: int | None = None,
        max_height: int | None = None,
        *,
        keyframe_sampling: str | None = None,
        **kwargs,
    ) -> tuple[npt.NDArray, VideoSourceMetadata, list[int], list[int]]:
        import PyNvVideoCodec as nvc

        from vllm.multimodal.gpu_ipc_memory import get_mm_gpu_ipc_pool

        # Codec-aware resolution: read the motion vectors in the same decode.
        want_motion = MOTION_REQUESTED.get()
        invalid_video = False
        try:
            decoder_max_width, decoder_max_height = cls._validate_decoder_caps(
                data,
                nvc,
                max_width=max_width,
                max_height=max_height,
            )
            gpu_source = cls._read_source_metadata(
                data,
                nvc,
                decoder_max_width,
                decoder_max_height,
                include_keyframes=keyframe_sampling is not None or want_motion,
                decode_stats=want_motion,
            )
        except Exception as exc:
            if not isinstance(exc, _pynvvideocodec_exception_types(nvc)):
                raise
            invalid_video = True
        if invalid_video:
            raise ValueError("Invalid or unsupported video file.")
        check_frame_pixel_limit(gpu_source.width, gpu_source.height)
        source = loader_cls._prepare_source(gpu_source.source)
        frame_idx = loader_cls.compute_frames_index_to_sample(
            source=source, target=target, **kwargs
        )
        uniform_idx = frame_idx
        if keyframe_sampling is not None:
            snap = (
                _sample_partial_keyframes
                if keyframe_sampling == "nearest_partial"
                else _sample_nearest_keyframes
            )
            frame_idx = snap(
                frame_idx,
                gpu_source.key_frame_indices,
                source.total_frames_num,
            )
        charge_sampled_frames(len(frame_idx), gpu_source.width, gpu_source.height)
        raw_frame_bytes = len(frame_idx) * gpu_source.height * gpu_source.width * 3
        pool = get_mm_gpu_ipc_pool()
        if want_motion and frame_idx:
            if gpu_source.codec in NVDEC_MV_CODECS:
                lease = contextlib.nullcontext()
                if pool is not None and raw_frame_bytes:
                    lease = pool.acquire(raw_frame_bytes * _PYNVVC_LEASE_MULTIPLIER)
                with lease:
                    frames, motion = cls._decode_with_motion(
                        data,
                        frame_idx,
                        nvc,
                        decoder_max_width,
                        decoder_max_height,
                        gpu_source,
                        keyframe_aligned=keyframe_sampling is not None,
                    )
                DECODED_MOTION.set(motion)
                valid_frame_indices = frame_idx[: int(frames.shape[0])]
                return frames, source, frame_idx, valid_frame_indices
            DECODED_MOTION.set(
                CodecMotion(
                    "unsupported",
                    codec=gpu_source.codec,
                    reason=f"NVDEC exports no motion vectors for {gpu_source.codec!r}",
                    num_frames=source.total_frames_num,
                )
            )

        def decode(indices: list[int]) -> npt.NDArray:
            if pool is None or raw_frame_bytes == 0:
                return cls._decode_to_pinned_host(
                    data, indices, nvc, decoder_max_width, decoder_max_height
                )
            with pool.acquire(raw_frame_bytes * _PYNVVC_LEASE_MULTIPLIER):
                return cls._decode_to_pinned_host(
                    data, indices, nvc, decoder_max_width, decoder_max_height
                )

        try:
            frames = decode(frame_idx)
        except ValueError:
            # Some streams flag keyframes that NVDEC cannot start decoding at
            # (e.g. open-GOP I-frames whose following pictures reference
            # earlier ones). Seeking straight to one fails, whereas the uniform
            # samples are reached by decoding through from an earlier picture.
            if frame_idx == uniform_idx:
                raise
            logger.debug(
                "PyNvVideoCodec: decode from snapped keyframes failed; "
                "retrying with uniform sampling."
            )
            frame_idx = uniform_idx
            frames = decode(frame_idx)

        valid_frame_indices = frame_idx[: int(frames.shape[0])]
        return frames, source, frame_idx, valid_frame_indices
