# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Motion scores of sampled video frames, read from the compressed stream.

For every sampled frame this module returns a score grid (16 x 16 units over
the picture) computed from the motion vectors the decoder exports while it
decodes the frame and the three frames before it. Nothing is re-encoded: a
format whose decoder exports no motion vectors is reported as unsupported and
the caller falls back to its default sizes.

Steps:

1. Packet scan: every packet's pts and keyframe flag, without decoding.
   Frame `i` is the packet with the `i`-th smallest pts (display order,
   the numbering video loaders use for `frames_indices`).
2. Windows: a sampled frame is scored from its own vectors and those of the
   `WINDOW - 1` frames before it. An intra-coded keyframe has no vectors, so
   the frames after it are read too.
3. One decode job per group of pictures (GOP) holding the first frame of a
   window, run on a thread pool. Frames that are neither wanted nor used as a
   reference are skipped by the decoder.
4. Per frame and per unit: block-size, motion, skip and intra signals from the
   vectors; per window they are combined into one score per unit.

The scoring constants follow the reference implementation this was ported
from (zero-shot codec-aware resolution); see `window_score`.
"""

from __future__ import annotations

import bisect
import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import numpy.typing as npt

# Decoders that export motion vectors through libavcodec's `+export_mvs`.
# H.265, VP9 and AV1 decoders in FFmpeg do not export them.
MV_CODECS = frozenset({"h264", "mpeg4", "mpeg2video", "mpeg1video", "h263"})
# Codecs whose NVDEC decode statistics (PyNvVideoCodec `enableDecodeStats`)
# carry motion vectors: one per 16 x 16 macroblock and reference list.
NVDEC_MV_CODECS = frozenset({"h264", "hevc"})
NVDEC_MB = 16
GRID = (16, 16)  # units the picture is scored on (rows, columns)
WINDOW = 4  # frames of motion per sampled frame
KEYFRAME_RETRY = 8  # earlier keyframes tried when a GOP decode comes up short
W_SIZE, W_MOTION = 1.0, 1.0  # weights of the block-size and the motion term
MV_SAT = 256.0  # motion saturates at 256 quarter pixels summed over a window
SKIP_PEN = 0.1  # a fully skipped unit keeps 10% of its score
INTRA = 0.3  # score of intra-coded (uncovered) area
DEFAULT_WORKERS = 8


class CodecMotionError(RuntimeError):
    """The stream breaks an assumption the motion read relies on."""


@dataclass(frozen=True)
class PacketScan:
    codec: str
    width: int
    height: int
    pts: tuple[int, ...]  # pts of every frame, ascending: frame i <-> pts[i]
    keyframe_pts: tuple[int, ...]  # pts of every keyframe packet, ascending

    @property
    def num_frames(self) -> int:
        return len(self.pts)

    def keyframe_frames(self) -> list[int]:
        """Frame numbers of the keyframes."""
        return [bisect.bisect_left(self.pts, k) for k in self.keyframe_pts]

    def gop_of(self, frame: int) -> int:
        """Number of the GOP holding `frame`: the last keyframe at or before it."""
        return bisect.bisect_right(self.keyframe_pts, self.pts[frame]) - 1


def _open(data: bytes):
    import av

    return av.open(io.BytesIO(data), mode="r")


def scan_packets(data: bytes) -> PacketScan:
    """Read every video packet's pts and keyframe flag. No decoding."""
    with _open(data) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context.name
        width, height = stream.codec_context.width, stream.codec_context.height
        pts: list[int] = []
        keyframes: list[int] = []
        for packet in container.demux(stream):
            if packet.size == 0:  # flush packets carry no frame
                continue
            if packet.pts is None or packet.is_discard or packet.is_corrupt:
                raise CodecMotionError("packet without a usable pts")
            pts.append(packet.pts)
            if packet.is_keyframe:
                keyframes.append(packet.pts)
    pts.sort()
    keyframes.sort()
    if not pts or len(set(pts)) != len(pts):
        raise CodecMotionError("missing or duplicate pts")
    if not keyframes or keyframes[0] != pts[0]:
        raise CodecMotionError("the first frame is not a keyframe")
    return PacketScan(codec, width, height, tuple(pts), tuple(keyframes))


@dataclass(frozen=True)
class Window:
    sample: int  # the sampled frame number
    frames: tuple[int, ...]  # frames whose vectors make up its score


@dataclass
class GroupJob:
    """One independent decode: a GOP, the frames wanted in it, start points."""

    gop: int
    want: dict[int, int]  # pts -> frame number, every frame whose vectors count
    start_pts: list[int]  # keyframe pts to start from, in the order to try
    windows: list[int] = field(default_factory=list)  # window positions served


def sample_windows(
    indices: list[int],
    scan: PacketScan,
    window: int = WINDOW,
    keyframe_lookahead_only: bool = False,
) -> list[Window]:
    """The frames whose motion vectors score each sampled frame.

    An I-frame has no vectors, so a sampled keyframe also looks ahead. With
    `keyframe_lookahead_only` (keyframe-aligned sampling) a sampled keyframe is
    scored from itself and the frames after it only: the frames before it end
    the previous GOP, and decoding them would walk that whole GOP."""
    keyframes = set(scan.keyframe_pts)
    out = []
    for i in indices:
        is_key = scan.pts[i] in keyframes
        if is_key and keyframe_lookahead_only:
            frames = [i]
        else:
            frames = list(range(max(0, i - window + 1), i + 1))
        if is_key:
            frames += list(range(i + 1, min(scan.num_frames, i + window)))
        out.append(Window(i, tuple(frames)))
    return out


def plan_jobs(windows: list[Window], scan: PacketScan) -> list[GroupJob]:
    """One decode job per GOP that holds the first frame of a window. A decode
    that comes up short (broken or open GOP) is retried from up to
    `KEYFRAME_RETRY` earlier keyframes and finally from the first one."""
    jobs: dict[int, GroupJob] = {}
    kf = scan.keyframe_pts
    for k, win in enumerate(windows):
        g = scan.gop_of(min(win.frames))
        if g not in jobs:
            retry = list(kf[:g][::-1][:KEYFRAME_RETRY])
            if g > KEYFRAME_RETRY:
                retry.append(kf[0])
            jobs[g] = GroupJob(g, {}, [kf[g]] + retry)
        job = jobs[g]
        job.windows.append(k)
        for j in win.frames:
            job.want[scan.pts[j]] = j
    return list(jobs.values())


def motion_vector_array(frame) -> npt.NDArray[np.int32] | None:
    """A frame's exported motion vectors as (N, 8) int32, or None.

    Columns: dst_x, dst_y (block centre), w, h, motion_x, motion_y, source,
    motion_scale.
    """
    side = frame.side_data.get("MOTION_VECTORS")
    if side is None:
        return None
    a = side.to_ndarray()
    if len(a) == 0:
        return None
    return np.stack(
        [
            a["dst_x"],
            a["dst_y"],
            a["w"],
            a["h"],
            a["motion_x"],
            a["motion_y"],
            a["source"],
            a["motion_scale"],
        ],
        1,
    ).astype(np.int32)


def nvdec_block_array(
    stats: dict[str, Any], width: int
) -> npt.NDArray[np.int32] | None:
    """One frame's NVDEC decode statistics as `motion_vector_array` rows, or
    None for a frame without inter macroblocks.

    NVDEC reports one vector per 16 x 16 macroblock and reference list in
    quarter pixels, with `cu_type` 0 for intra macroblocks. Every inter
    macroblock becomes a 16 x 16 block with its list-0 vector; a non-zero
    list-1 vector adds a second entry, as libavcodec lists the two vectors of a
    bi-predicted block. Partitions finer than a macroblock are not reported, so
    the block-size term of the score is 0 here.
    """
    cu_type = np.asarray(stats["cu_type"])
    n = cu_type.size
    cols = (width + NVDEC_MB - 1) // NVDEC_MB
    if n == 0 or n % cols:
        return None
    inter = cu_type != 0
    if not inter.any():
        return None
    rows, columns = np.divmod(np.arange(n), cols)
    parts = []
    for kx, ky, source in (("mv0_x", "mv0_y", -1), ("mv1_x", "mv1_y", 1)):
        if len(stats.get(kx, ())) != n:
            continue
        mx = np.asarray(stats[kx])
        my = np.asarray(stats[ky])
        sel = inter if source < 0 else inter & ((mx != 0) | (my != 0))
        k = int(sel.sum())
        parts.append(
            np.stack(
                [
                    columns[sel] * NVDEC_MB + NVDEC_MB // 2,
                    rows[sel] * NVDEC_MB + NVDEC_MB // 2,
                    np.full(k, NVDEC_MB),
                    np.full(k, NVDEC_MB),
                    mx[sel],
                    my[sel],
                    np.full(k, source),
                    np.full(k, 4),  # quarter pixels
                ],
                1,
            )
        )
    if not parts:
        return None
    return np.concatenate(parts).astype(np.int32)


@dataclass(frozen=True)
class MacroblockStats:
    """One frame's NVDEC macroblock statistics in raster order: `cu_type` (0
    for intra) and the list-0 / list-1 vectors in quarter pixels (`mv1_*`
    zero where a macroblock has no list-1 vector)."""

    cu_type: npt.NDArray[np.integer]
    mv0_x: npt.NDArray[np.integer]
    mv0_y: npt.NDArray[np.integer]
    mv1_x: npt.NDArray[np.integer]
    mv1_y: npt.NDArray[np.integer]

    @classmethod
    def from_parsed(cls, stats: dict[str, Any]) -> MacroblockStats:
        """From PyNvVideoCodec's `DecodedFrame.ParseDecodeStats()`."""
        cu_type = np.asarray(stats["cu_type"], dtype=np.int32)
        n = cu_type.size

        def field(name: str) -> npt.NDArray[np.int32]:
            v = stats.get(name, ())
            if len(v) != n:
                return np.zeros(n, np.int32)
            return np.asarray(v, dtype=np.int32)

        return cls(
            cu_type, field("mv0_x"), field("mv0_y"), field("mv1_x"), field("mv1_y")
        )


@lru_cache(maxsize=32)
def _macroblock_units(
    n: int, width: int, height: int, gh: int, gw: int
) -> npt.NDArray[np.int64] | None:
    """Unit of every macroblock (by its centre, as `unit_stats` assigns
    blocks), or None when `n` macroblocks do not tile a `width` picture."""
    cols = (width + NVDEC_MB - 1) // NVDEC_MB
    if n == 0 or n % cols:
        return None
    rows, columns = np.divmod(np.arange(n), cols)
    cx = np.clip(columns * NVDEC_MB + NVDEC_MB // 2, 0, width - 1)
    cy = np.clip(rows * NVDEC_MB + NVDEC_MB // 2, 0, height - 1)
    return np.minimum(cy * gh // height, gh - 1) * gw + np.minimum(
        cx * gw // width, gw - 1
    )


def macroblock_unit_stats(
    mb: MacroblockStats, height: int, width: int, gh: int, gw: int
) -> npt.NDArray[np.float64] | None:
    """`unit_stats` of a frame's NVDEC macroblock statistics, computed on the
    macroblock grid; equal to `unit_stats(nvdec_block_array(...))`."""
    units = _macroblock_units(mb.cu_type.size, width, height, gh, gw)
    if units is None:
        return None
    inter = mb.cu_type != 0
    if not inter.any():
        return None
    area = float(NVDEC_MB * NVDEC_MB)
    m0 = np.hypot(mb.mv0_x, mb.mv0_y) * inter
    has1 = inter & ((mb.mv1_x != 0) | (mb.mv1_y != 0))
    m1 = np.hypot(mb.mv1_x, mb.mv1_y) * has1
    n = gh * gw

    def per_unit(values: npt.NDArray) -> npt.NDArray[np.float64]:
        return np.bincount(units, weights=values * area, minlength=n)

    covered = per_unit(inter.astype(np.float64))
    return np.stack(
        [
            per_unit(inter + has1.astype(np.float64)),
            np.zeros(n),  # 16 x 16 blocks: no block-size term
            per_unit(m0 + m1),
            per_unit((inter & (m0 == 0)).astype(np.float64)),
            covered,
        ]
    )


def unit_stats(
    mv: npt.NDArray[np.int32] | None, height: int, width: int, gh: int, gw: int
) -> npt.NDArray[np.float64] | None:
    """Per-unit sums for one frame: (5, gh*gw) rows
    [area, area*size, area*motion, area*skip, covered area].

    Per block: size = 1 - min(block area, 256) / 256 (small blocks: the encoder
    needed detail here); motion = vector length in quarter pixels; skip = 1 for
    a 16 x 16 block with zero motion. A block belongs to the unit holding its
    centre. A block listed twice (bi-prediction) counts its area once in the
    coverage row."""
    if mv is None:
        return None
    n = gh * gw
    w, h = mv[:, 2], mv[:, 3]
    area = (w * h).astype(np.float64)
    cx = np.clip(mv[:, 0], 0, width - 1)
    cy = np.clip(mv[:, 1], 0, height - 1)
    unit = np.minimum(cy * gh // height, gh - 1) * gw + np.minimum(
        cx * gw // width, gw - 1
    )
    motion = np.hypot(mv[:, 4].astype(np.float64), mv[:, 5].astype(np.float64)) * (
        4.0 / np.maximum(mv[:, 7], 1)
    )
    size = 1.0 - np.minimum(area, 256.0) / 256.0
    skip = ((w == 16) & (h == 16) & (motion == 0)).astype(np.float64)
    position = cy.astype(np.int64) * 65536 + cx
    _, which, entries = np.unique(position, return_inverse=True, return_counts=True)

    def per_unit(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.bincount(unit, weights=values, minlength=n)

    return np.stack(
        [
            per_unit(area),
            per_unit(area * size),
            per_unit(area * motion),
            per_unit(area * skip),
            per_unit(area / entries[which]),
        ]
    )


def window_score(
    stats: list[npt.NDArray[np.float64] | None],
    height: int,
    width: int,
    gh: int,
    gw: int,
) -> npt.NDArray[np.float64] | None:
    """Per-frame sums of one window -> a (gh, gw) score grid, or None when no
    frame of the window has vectors.

        size_u   = mean over frames of the area-weighted block-size term
        motion_u = min(sum over frames of the area-weighted |mv| / MV_SAT, 1)
        skip_u   = min over frames of the skipped-area fraction
        intra_u  = mean over frames of the uncovered-area fraction
        score_u  = (1 - intra_u) * (size_u + motion_u)
                   * (1 - skip_u * (1 - SKIP_PEN)) + intra_u * INTRA
    """
    st = [s for s in stats if s is not None]
    if not st:
        return None
    S = np.stack(st)  # (frames, 5, units)
    A = np.maximum(S[:, 0], 1e-9)
    size = (S[:, 1] / A).mean(0)
    motion = np.minimum((S[:, 2] / A).sum(0) / MV_SAT, 1.0)
    skipped = (S[:, 3] / A).min(0)
    unit_area = (height / gh) * (width / gw)
    intra = np.clip(1.0 - S[:, 4] / unit_area, 0.0, 1.0).mean(0)
    score = (W_SIZE * size + W_MOTION * motion) * (1.0 - skipped * (1.0 - SKIP_PEN))
    return ((1.0 - intra) * score + intra * INTRA).reshape(gh, gw)


def scores_from_stats(
    windows: list[Window],
    stats: dict[int, npt.NDArray[np.float64] | None],
    height: int,
    width: int,
    grid: tuple[int, int] = GRID,
) -> tuple[npt.NDArray[np.float32], int]:
    """Score grid of every window from per-frame `unit_stats`, and the number
    of windows without any vectors (scored as intra)."""
    gh, gw = grid
    scores = np.zeros((len(windows), gh, gw), dtype=np.float32)
    no_motion = 0
    for k, win in enumerate(windows):
        score = window_score([stats.get(j) for j in win.frames], height, width, gh, gw)
        if score is None:  # an all-intra stretch: scored as intra
            no_motion += 1
            score = np.full((gh, gw), INTRA)
        scores[k] = score
    return scores, no_motion


def frame_number_scan(
    codec: str,
    width: int,
    height: int,
    num_frames: int,
    keyframes: list[int] | tuple[int, ...],
) -> PacketScan:
    """A `PacketScan` for a decoder that numbers frames itself (pts = frame
    number), from its frame count and keyframe frame numbers."""
    kf = sorted({int(k) for k in keyframes if 0 <= int(k) < num_frames})
    if num_frames <= 0 or not kf or kf[0] != 0:
        raise CodecMotionError("the first frame is not a keyframe")
    return PacketScan(codec, width, height, tuple(range(num_frames)), tuple(kf))


@dataclass
class _GroupResult:
    stats: dict[int, npt.NDArray[np.float64] | None]
    rgb: dict[int, npt.NDArray[np.uint8]]
    height: int
    width: int
    retries: int


def _decode_group(
    data: bytes,
    job: GroupJob,
    grid: tuple[int, int],
    fast: bool,
    rgb_frames: frozenset[int] = frozenset(),
) -> _GroupResult:
    """Decode one GOP from its keyframe: the wanted frames' motion sums and
    the RGB pixels of the frames in `rgb_frames`."""
    stats: dict[int, npt.NDArray[np.float64] | None] = {}
    rgb: dict[int, npt.NDArray[np.uint8]] = {}
    for attempt, seek_pts in enumerate(job.start_pts):
        stats, rgb = {}, {}
        height = width = 0
        with _open(data) as container:
            stream = container.streams.video[0]
            ctx = stream.codec_context
            options = {"flags2": "+export_mvs"}
            if fast and not rgb_frames:
                # The pixels are not used: the deblocking filter does not change
                # the vectors, so skip it.
                options["skip_loop_filter"] = "all"
            ctx.options = options
            ctx.thread_count = 1
            container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
            for packet in container.demux(stream):
                # Decode wanted frames fully; skip other frames nobody predicts
                # from.
                ctx.skip_frame = (
                    "DEFAULT"
                    if (packet.pts in job.want or packet.size == 0)
                    else "NONREF"
                )
                for frame in packet.decode():
                    i = job.want.get(frame.pts)
                    if i is None or i in stats:
                        continue
                    if not height:
                        height, width = frame.height, frame.width
                    stats[i] = unit_stats(
                        motion_vector_array(frame), height, width, *grid
                    )
                    if i in rgb_frames:
                        rgb[i] = frame.to_ndarray(format="rgb24")
                if len(stats) == len(job.want):
                    break
        if len(stats) == len(job.want):
            return _GroupResult(stats, rgb, height, width, attempt)
    raise CodecMotionError(
        f"GOP {job.gop}: decoded {len(stats)} of {len(job.want)} wanted frames"
    )


_POOL: ThreadPoolExecutor | None = None
_POOL_WORKERS = 0
_POOL_LOCK = threading.Lock()


def _get_pool(workers: int) -> ThreadPoolExecutor:
    global _POOL, _POOL_WORKERS
    with _POOL_LOCK:
        if _POOL is None or workers != _POOL_WORKERS:
            if _POOL is not None:
                _POOL.shutdown(wait=False)
            _POOL = ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="vllm-codec-motion"
            )
            _POOL_WORKERS = workers
        return _POOL


@dataclass
class CodecMotion:
    """Motion information of the sampled frames of one video.

    `frame_scores[k]` is the (16, 16) score grid of the frame
    `frames_indices[k]`. `keyframes` are the frame numbers of the stream's
    keyframes (scene cuts are read from their spacing).
    """

    status: str  # "ok" | "unsupported" | "error"
    codec: str = ""
    frames_indices: list[int] = field(default_factory=list)
    frame_scores: npt.NDArray[np.float32] | None = None
    keyframes: list[int] = field(default_factory=list)
    num_frames: int = 0
    no_motion: int = 0
    reason: str = ""
    timing_ms: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.frame_scores is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "codec": self.codec,
            "frames_indices": list(self.frames_indices),
            "frame_scores": self.frame_scores,
            "keyframes": list(self.keyframes),
            "num_frames": self.num_frames,
            "no_motion": self.no_motion,
            "reason": self.reason,
            "timing_ms": dict(self.timing_ms),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CodecMotion:
        return cls(**d)


def score_frames(
    data: bytes,
    scan: PacketScan,
    frames_indices: list[int],
    *,
    workers: int = DEFAULT_WORKERS,
    fast: bool = True,
    keep_rgb: bool = False,
    grid: tuple[int, int] = GRID,
) -> tuple[CodecMotion, dict[int, npt.NDArray[np.uint8]]]:
    """Motion scores of the frames `frames_indices` of a scanned stream and,
    with `keep_rgb`, their RGB pixels from the same decode (keyed by frame
    number). Raises `CodecMotionError` when a GOP cannot be decoded."""
    t0 = time.perf_counter()
    # A header can announce more frames than there are packets.
    idx = [min(max(int(i), 0), scan.num_frames - 1) for i in frames_indices]
    gh, gw = grid
    windows = sample_windows(idx, scan)
    jobs = plan_jobs(windows, scan)
    wanted_rgb = frozenset(idx) if keep_rgb else frozenset()

    def run(job: GroupJob) -> _GroupResult:
        mine = frozenset(windows[k].sample for k in job.windows) & wanted_rgb
        return _decode_group(data, job, grid, fast, mine)

    if workers > 1 and len(jobs) > 1:
        results = list(_get_pool(workers).map(run, jobs))
    else:
        results = [run(j) for j in jobs]
    t_decode = time.perf_counter()
    scores = np.zeros((len(idx), gh, gw), dtype=np.float32)
    rgb: dict[int, npt.NDArray[np.uint8]] = {}
    no_motion = 0
    for job, res in zip(jobs, results):
        rgb.update(res.rgb)
        job_windows = [windows[k] for k in job.windows]
        job_scores, job_no_motion = scores_from_stats(
            job_windows, res.stats, res.height, res.width, grid
        )
        scores[job.windows] = job_scores
        no_motion += job_no_motion
    t_end = time.perf_counter()
    motion = CodecMotion(
        "ok",
        codec=scan.codec,
        frames_indices=[int(i) for i in frames_indices],
        frame_scores=scores,
        keyframes=scan.keyframe_frames(),
        num_frames=scan.num_frames,
        no_motion=no_motion,
        timing_ms={
            "decode": (t_decode - t0) * 1e3,
            "score": (t_end - t_decode) * 1e3,
            "gop_jobs": float(len(jobs)),
            "retries": float(sum(r.retries for r in results)),
        },
    )
    return motion, rgb


def read_motion(
    data: bytes,
    frames_indices: list[int],
    *,
    workers: int = DEFAULT_WORKERS,
    fast: bool = True,
    grid: tuple[int, int] = GRID,
) -> CodecMotion:
    """Motion score grids of the frames `frames_indices` of the encoded video.

    Never raises for a stream it cannot read: the result's `status` says why
    and the caller keeps its default frame sizes.
    """
    t0 = time.perf_counter()
    try:
        scan = scan_packets(data)
    except Exception as e:  # unreadable container or stream
        return CodecMotion("error", reason=f"packet scan: {e}")
    t_scan = (time.perf_counter() - t0) * 1e3
    if scan.codec not in MV_CODECS:
        return CodecMotion(
            "unsupported",
            codec=scan.codec,
            reason=f"{scan.codec} exports no motion vectors",
            num_frames=scan.num_frames,
            timing_ms={"scan": t_scan},
        )
    if not frames_indices:
        return CodecMotion("error", codec=scan.codec, reason="no sampled frames")
    try:
        motion, _ = score_frames(
            data, scan, frames_indices, workers=workers, fast=fast, grid=grid
        )
    except Exception as e:
        return CodecMotion(
            "error",
            codec=scan.codec,
            reason=f"decode: {e}",
            num_frames=scan.num_frames,
        )
    motion.timing_ms["scan"] = t_scan
    return motion


# Motion that a decoder computed while it decoded the frames (the `codec_pyav`
# and `pynvvideocodec` backends); `attach_codec_motion` takes it instead of
# reading the stream again.
DECODED_MOTION: ContextVar[CodecMotion | None] = ContextVar(
    "vllm_codec_decoded_motion", default=None
)
# Set while a video is loaded for codec-aware resolution: decoders that can
# read motion during the decode (`pynvvideocodec`) then do so.
MOTION_REQUESTED: ContextVar[bool] = ContextVar(
    "vllm_codec_motion_requested", default=False
)


def default_workers() -> int:
    return max(1, min(DEFAULT_WORKERS, os.cpu_count() or 1))
