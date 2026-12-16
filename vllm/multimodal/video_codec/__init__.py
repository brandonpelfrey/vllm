# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Codec-aware video resolution.

A video's frames are sampled and decoded as usual, by whichever loader and
decoder backend the model uses. In addition, the motion vectors the stream
already carries are read for the sampled frames (`motion.read_motion`) and
attached to the video metadata under `CODEC_METADATA_KEY`. A model processor
that supports it then gives every tubelet (group of frames embedded together)
its own size within a token budget (`plan.codec_plan`): still or simple
tubelets get fewer tokens, moving or detailed ones and scene cuts keep more.

Enable it with the video media I/O options, server-wide or per request::

    --media-io-kwargs '{"video": {"codec_resolution": {"keep": 0.5}}}'

`keep` is the fraction of the model's default video tokens to keep. With
`"uniform": true` every tubelet gets the same size within the same budget and
no motion is read: plain shrinking, the baseline to compare against. Formats
whose decoder exports no motion vectors (e.g. H.265, VP9, AV1 in FFmpeg) keep
their default sizes; nothing is re-encoded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vllm.logger import init_logger

from .motion import (
    DECODED_MOTION,
    GRID,
    MV_CODECS,
    CodecMotion,
    default_workers,
    read_motion,
)
from .plan import CodecPlan, SizeOption, codec_plan

logger = init_logger(__name__)

CODEC_METADATA_KEY = "codec_motion"
CODEC_KWARG = "codec_resolution"


@dataclass(frozen=True)
class CodecResolutionConfig:
    keep: float = 0.5
    workers: int = 0  # 0: default
    fast: bool = True  # skip the deblocking filter of the motion decode
    keyframe_every: int = 16
    # Every tubelet at the same size within the same budget, without reading
    # motion: the plain-shrinking baseline for codec-aware resolution.
    uniform: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < float(self.keep) <= 1.0:
            raise ValueError(
                f"codec_resolution.keep must be in (0, 1], got {self.keep!r}"
            )
        if int(self.workers) < 0:
            raise ValueError("codec_resolution.workers must be >= 0")
        if int(self.keyframe_every) < 0:
            raise ValueError("codec_resolution.keyframe_every must be >= 0")

    @classmethod
    def parse(cls, value: Any) -> CodecResolutionConfig | None:
        """`None`/`False` disable it; a number is the keep ratio; a dict holds
        the fields of this class."""
        if value is None or value is False:
            return None
        if value is True:
            return cls()
        if isinstance(value, (int, float)):
            return cls(keep=float(value))
        if isinstance(value, dict):
            if not value.get("enabled", True):
                return None
            known = {"keep", "workers", "fast", "keyframe_every", "uniform"}
            unknown = set(value) - known - {"enabled"}
            if unknown:
                raise ValueError(
                    f"unknown codec_resolution options: {', '.join(sorted(unknown))}"
                )
            return cls(**{k: value[k] for k in known if k in value})
        raise ValueError(f"invalid codec_resolution value: {value!r}")


def attach_codec_motion(
    data: bytes, metadata: dict[str, Any], config: CodecResolutionConfig
) -> dict[str, Any]:
    """Read the motion of the sampled frames and store it in `metadata`."""
    frames_indices = metadata.get("frames_indices")
    decoded = DECODED_MOTION.get()
    if frames_indices and config.uniform:
        # No motion anywhere: the plan gives every tubelet the same size.
        motion = CodecMotion(
            "ok",
            frames_indices=[int(i) for i in frames_indices],
            frame_scores=np.zeros((len(frames_indices), *GRID), dtype=np.float32),
        )
    elif not frames_indices:
        motion = CodecMotion("error", reason="the loader returned no frames_indices")
    elif decoded is not None and (
        not decoded.ok or list(decoded.frames_indices) == list(frames_indices)
    ):
        # The decoder read the vectors while it decoded these frames.
        motion = decoded
    else:
        motion = read_motion(
            data,
            list(frames_indices),
            workers=config.workers or default_workers(),
            fast=config.fast,
        )
    if not motion.ok:
        logger.debug(
            "codec_resolution: default sizes for this video (%s: %s)",
            motion.status,
            motion.reason,
        )
    info = motion.to_dict()
    info["keep"] = float(config.keep)
    info["keyframe_every"] = 0 if config.uniform else int(config.keyframe_every)
    metadata[CODEC_METADATA_KEY] = info
    return metadata


def get_codec_motion(
    metadata: dict[str, Any] | None,
) -> tuple[CodecMotion, float, int] | None:
    """(motion, keep, keyframe_every) of a video whose metadata carries usable
    motion scores, else None."""
    if not metadata:
        return None
    info = metadata.get(CODEC_METADATA_KEY)
    if not info:
        return None
    info = dict(info)
    keep = float(info.pop("keep"))
    keyframe_every = int(info.pop("keyframe_every", 16))
    motion = CodecMotion.from_dict(info)
    if not motion.ok:
        return None
    if list(motion.frames_indices) != [int(i) for i in metadata["frames_indices"]]:
        logger.warning_once(
            "codec_resolution: the frames changed after the motion read; "
            "default sizes are used"
        )
        return None
    return motion, keep, keyframe_every


def strip_codec_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """`metadata` without the codec entry (for processors that reject unknown
    metadata keys)."""
    if CODEC_METADATA_KEY not in metadata:
        return metadata
    return {k: v for k, v in metadata.items() if k != CODEC_METADATA_KEY}


__all__ = [
    "CODEC_KWARG",
    "CODEC_METADATA_KEY",
    "MV_CODECS",
    "CodecMotion",
    "CodecPlan",
    "CodecResolutionConfig",
    "SizeOption",
    "attach_codec_motion",
    "codec_plan",
    "get_codec_motion",
    "read_motion",
    "strip_codec_metadata",
]
