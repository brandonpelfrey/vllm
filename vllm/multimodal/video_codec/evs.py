# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Efficient Video Sampling (EVS) on tubelets of different sizes.

EVS keeps the tokens that differ most from the co-located token of the
previous tubelet. With codec-aware resolution consecutive tubelets can have
different token grids, so the previous tubelet's embedding map is resampled
(bilinear) to the current grid before the comparison. With equal grids this is
exactly `vllm.multimodal.video_prune.evs.compute_retention_mask`.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def retained_tokens_count(tokens_per_tubelet: Sequence[int], q: float) -> int:
    """Tokens EVS keeps at pruning rate `q`: all of the first tubelet's at
    least (as `compute_retained_tokens_count`)."""
    total = int(sum(tokens_per_tubelet))
    if not tokens_per_tubelet:
        return 0
    return max(int(tokens_per_tubelet[0]), int(total * (1 - q)))


def variable_retention_mask(
    embeds: torch.Tensor,
    grids: Sequence[tuple[int, int]],
    q: float,
) -> tuple[torch.Tensor, list[int]]:
    """Retention mask over `embeds` (sum of h*w rows, hidden) laid out tubelet
    after tubelet, each tubelet a row-major (h, w) grid of tokens.

    Returns the boolean mask and the number of kept tokens per tubelet."""
    sizes = [int(h) * int(w) for h, w in grids]
    assert embeds.shape[0] == sum(sizes), (embeds.shape, sum(sizes))
    parts = embeds.split(sizes)
    dissim = []
    prev_map = None
    for (h, w), part in zip(grids, parts):
        cur_map = part.reshape(h, w, -1)
        if prev_map is None:
            d = torch.full((h, w), 255.0, device=part.device, dtype=torch.float32)
        else:
            if prev_map.shape[:2] != (h, w):
                prev = F.interpolate(
                    prev_map.permute(2, 0, 1)[None].float(),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )[0].permute(1, 2, 0)
            else:
                prev = prev_map
            sim = F.cosine_similarity(cur_map.float(), prev.float(), dim=-1)
            d = 1 - sim
        dissim.append(d.reshape(-1))
        prev_map = cur_map
    flat = torch.cat(dissim)
    keep = retained_tokens_count(sizes, q)
    order = torch.argsort(flat, dim=-1, descending=True, stable=True)
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask.index_fill_(0, order[:keep], True)
    kept = [int(m.sum()) for m in mask.split(sizes)]
    return mask, kept
