# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The size of every tubelet (group of frames embedded together) of a video,
from the motion scores of its frames and a token budget.

A model describes the sizes it can embed a tubelet at as a list of
`SizeOption`s ordered by token count, the last one being its default ("dense")
size. The plan gives every tubelet one of them so that the video stays within
`keep` x the dense token count:

1. tubelet score = unit-wise maximum of its frames' score grids, then the mean
   over the grid;
2. keyframe tubelets: one tubelet in `keyframe_every` stays at the dense size.
   They are the tubelets that show a scene cut (a keyframe of the stream that
   is off the encoder's regular cadence); with more cuts than places the
   highest scores win, with fewer, evenly spaced tubelets fill up;
3. multiplier of every other tubelet: its score relative to the mean of those
   tubelets, limited to [0.5, 2], snapped to 0.5, 1 or 2 in log space and
   divided by the mean multiplier;
4. size: the option whose token count is closest to multiplier x base x dense
   tokens (ties to the larger), not below the floor;
5. base: the value from a fixed list whose plan has the most tokens within the
   budget;
6. left-over tokens raise tubelets by one option, highest score first, in one
   pass.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

KEYFRAME_EVERY = 16
SIZE_BINS = np.array([0.5, 1.0, 2.0])
BASES = [round(0.005 * k, 3) for k in range(1, 201)]  # 0.005 .. 1.00


@dataclass(frozen=True)
class SizeOption:
    """A size a tubelet can be embedded at."""

    height: int  # pixels
    width: int  # pixels
    tokens: int  # LLM tokens of one tubelet at this size


@dataclass
class CodecPlan:
    sizes: list[SizeOption]  # one per tubelet
    keyframe_tubelets: list[int]
    facts: dict[str, Any]

    @property
    def tokens(self) -> int:
        return sum(s.tokens for s in self.sizes)


def tubelet_scores(frame_scores: npt.NDArray, tubelet: int) -> npt.NDArray:
    """(frames, gh, gw) -> (tubelets, gh, gw): unit-wise maximum per tubelet.
    A last, incomplete tubelet uses the frames it has."""
    f = frame_scores.shape[0]
    g = -(-f // tubelet)
    pad = g * tubelet - f
    if pad:
        frame_scores = np.concatenate(
            [frame_scores, np.repeat(frame_scores[-1:], pad, axis=0)]
        )
    return frame_scores.reshape(g, tubelet, *frame_scores.shape[1:]).max(axis=1)


def keyframe_tubelets(
    indices: Sequence[int],
    keyframe_frames: Sequence[int],
    num_tubelets: int,
    tubelet: int,
    k: int,
    grids: npt.NDArray,
) -> tuple[list[int], dict[str, Any]]:
    """Pick at most `k` tubelets that stay at the dense size.

    Encoders place keyframes on a fixed cadence (the GOP length) and add extra
    ones at scene changes, so a keyframe off the cadence marks a cut. Two
    cadence styles are accepted (within one frame): the next periodic keyframe
    comes one GOP after the previous keyframe, or at a multiple of the GOP
    from the last periodic one. A cut belongs to the tubelet holding the first
    sampled frame at or after it."""
    kf = sorted(int(x) for x in keyframe_frames)
    intervals = np.diff(kf) if len(kf) > 1 else np.array([], int)
    cuts: list[int] = []
    if len(intervals):
        values, counts = np.unique(intervals, return_counts=True)
        modal = int(values[counts.argmax()])  # the GOP length used most
        last_periodic, prev = kf[0], kf[0]
        for key in kf[1:]:
            phase = (key - last_periodic) % modal
            if abs((key - prev) - modal) <= 1 or min(phase, modal - phase) <= 1:
                last_periodic = key  # on either cadence: a periodic keyframe
            else:
                cuts.append(key)  # off both cadences: a scene cut
            prev = key

    indices = list(indices)
    cut_tubelets: list[int] = []
    for key in cuts:
        p = bisect.bisect_left(indices, key)  # first sampled frame at/after cut
        if p < len(indices) and p // tubelet < num_tubelets:
            g = p // tubelet
            if g not in cut_tubelets:
                cut_tubelets.append(g)
    num_cut_tubelets = len(cut_tubelets)
    if len(cut_tubelets) > k:
        mean_scores = np.asarray([float(np.mean(grids[g])) for g in cut_tubelets])
        order = np.argsort(-mean_scores, kind="stable")[:k]
        cut_tubelets = [cut_tubelets[i] for i in order]

    chosen = list(cut_tubelets)
    even = [int(np.floor((i + 0.5) * num_tubelets / k)) for i in range(k)] if k else []
    for e in even + list(range(num_tubelets)):
        if len(chosen) >= min(k, num_tubelets):
            break
        if e not in chosen:
            chosen.append(e)
    info = {
        "keyframes": len(kf),
        "scene_cuts": len(cuts),
        "cut_tubelets": num_cut_tubelets,
        "keyframe_tubelets_from_cuts": len(cut_tubelets),
    }
    return sorted(chosen), info


_GOLDEN = 0.6180339887498949


def size_multipliers(scores: npt.NDArray) -> npt.NDArray:
    """Per-tubelet multipliers of the base scale, mean exactly 1. A video with
    no motion anywhere gets all ones."""
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0 or s.mean() <= 0:
        return np.ones(len(s))
    r = np.clip(s / s.mean(), 0.5, 2.0)
    m = SIZE_BINS[np.abs(np.log(r)[:, None] - np.log(SIZE_BINS)[None, :]).argmin(1)]
    return m / m.mean()


def option_for_scale(tokens: Sequence[int], scale: float, lo: int) -> int:
    """Index of the option (from `lo` on) whose token count is closest to
    `scale` x the dense option's (the last one); ties go to the larger."""
    target = scale * tokens[-1]
    best, best_err = lo, None
    for i in range(lo, len(tokens)):
        err = abs(tokens[i] - target)
        if best_err is None or err <= best_err:
            best, best_err = i, err
    return best


def floor_option(options: Sequence[SizeOption], keep: float) -> int:
    """Index of the smallest option a tubelet may get: half the dense side
    (a quarter of its tokens) from keep 0.485 up, a quarter of the side below."""
    dense = options[-1]
    frac = 0.5 if keep >= 0.485 else 0.25
    min_side = frac * max(dense.height, dense.width)
    for i, o in enumerate(options):
        if max(o.height, o.width) >= min_side - 1e-6:
            return i
    return len(options) - 1


def codec_plan(
    frame_scores: npt.NDArray,
    frames_indices: Sequence[int],
    keyframe_frames: Sequence[int],
    options: Sequence[SizeOption],
    keep: float,
    *,
    tubelet: int = 1,
    keyframe_every: int = KEYFRAME_EVERY,
) -> CodecPlan:
    """Size every tubelet of a video within `keep` x its dense token count.

    `frame_scores`: (frames, gh, gw) motion scores of the sampled frames;
    `frames_indices`: their frame numbers (ascending); `keyframe_frames`: frame
    numbers of the stream's keyframes; `options`: sizes ordered by tokens with
    the dense size last; `keep`: the fraction of dense tokens to keep (0, 1].
    """
    if not 0.0 < keep <= 1.0:
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    options = list(options)
    if not options:
        raise ValueError("no size options")
    tokens = [o.tokens for o in options]
    if any(b < a for a, b in zip(tokens, tokens[1:])):
        raise ValueError("size options must be ordered by token count")
    dense = len(options) - 1
    lo = floor_option(options, keep)

    grids = tubelet_scores(np.asarray(frame_scores, dtype=np.float64), tubelet)
    G = grids.shape[0]
    per_tubelet = int(np.floor(keep * tokens[dense] + 0.5))
    limit = G * per_tubelet
    k = G // keyframe_every if keyframe_every > 0 else 0
    keys, info = keyframe_tubelets(
        frames_indices, keyframe_frames, G, tubelet, k, grids
    )
    key_set = set(keys)
    rest = [g for g in range(G) if g not in key_set]
    score = [float(grids[g].mean()) for g in range(G)]
    mult = np.ones(G)
    if rest:
        mult[rest] = size_multipliers(np.asarray([score[g] for g in rest]))

    best: tuple[int, float, list[int]] | None = None
    for base in BASES:  # most tokens within the budget (ties: smaller base)
        choice = [
            dense if g in key_set else option_for_scale(tokens, mult[g] * base, lo)
            for g in range(G)
        ]
        total = sum(tokens[c] for c in choice)
        if best is None or (total <= limit and (best[0] > limit or total > best[0])):
            best = (total, base, choice)
    assert best is not None
    total, base, choice = best
    before, bumped = total, 0
    # Left-over tokens to the highest scores; equal scores (a still video, or
    # the uniform baseline) are spread evenly over the video, not front-loaded.
    for g in sorted(rest, key=lambda g: (-score[g], (g * _GOLDEN) % 1.0)):
        if choice[g] >= dense:
            continue
        cost = tokens[choice[g] + 1] - tokens[choice[g]]
        if total + cost <= limit:
            choice[g] += 1
            total += cost
            bumped += 1

    sizes = [options[c] for c in choice]
    facts = {
        "keep": keep,
        "tubelets": G,
        "budget": limit,
        "tokens": total,
        "dense_tokens": G * tokens[dense],
        "base": base,
        "tokens_at_base": before,
        "bumped": bumped,
        "floor": [options[lo].height, options[lo].width],
        "keyframe_tubelets": len(keys),
        **info,
    }
    return CodecPlan(sizes, keys, facts)
