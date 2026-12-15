# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode the sampled frames and their motion vectors in one pass.

For codec-aware resolution (`vllm.multimodal.video_codec`): every group of
pictures that holds a sampled frame is decoded once, on a thread pool, with
libavcodec's motion-vector export on. The decoded RGB frames go to the model
and the vectors become the frames' motion scores, so the stream is not read a
second time. Formats whose decoder exports no motion vectors are decoded the
same way without them.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from vllm.multimodal.video_codec.motion import (
    DECODED_MOTION,
    MV_CODECS,
    CodecMotion,
    default_workers,
    scan_packets,
    score_frames,
)

from .base import (
    VideoSourceMetadata,
    VideoTargetMetadata,
    charge_sampled_frames,
    check_frame_pixel_limit,
)


def _stream_fps(data: bytes) -> float:
    import io

    import av

    with av.open(io.BytesIO(data), mode="r") as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate or stream.base_rate
        return float(rate) if rate else 0.0


def decode_codec_pyav(
    loader_cls,
    data: bytes,
    target: VideoTargetMetadata,
    sampling_kwargs: dict,
    *,
    codec_workers: int = 0,
) -> tuple[npt.NDArray, VideoSourceMetadata, list[int], list[int]]:
    scan = scan_packets(data)
    check_frame_pixel_limit(scan.width, scan.height)
    fps = _stream_fps(data)
    total = scan.num_frames
    source = loader_cls._prepare_source(
        VideoSourceMetadata(total, fps, total / fps if fps > 0 else 0.0)
    )
    frame_idx = loader_cls.compute_frames_index_to_sample(
        source=source, target=target, **sampling_kwargs
    )
    charge_sampled_frames(len(frame_idx), scan.width, scan.height)
    workers = codec_workers or default_workers()
    motion, rgb = score_frames(
        data,
        scan,
        frame_idx,
        workers=workers,
        fast=False,
        keep_rgb=True,
    )
    clamped = [min(max(int(i), 0), total - 1) for i in frame_idx]
    frames = np.stack([rgb[i] for i in clamped])
    if scan.codec in MV_CODECS:
        DECODED_MOTION.set(motion)
    else:
        DECODED_MOTION.set(
            CodecMotion(
                "unsupported",
                codec=scan.codec,
                reason=f"{scan.codec} exports no motion vectors",
                num_frames=total,
            )
        )
    return frames, source, list(frame_idx), list(frame_idx)
