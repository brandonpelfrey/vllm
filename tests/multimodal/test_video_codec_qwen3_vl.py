# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Codec-aware video resolution on the Qwen3-VL family (CPU only)."""

from types import SimpleNamespace

import numpy as np
import torch
from transformers import BatchFeature

from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    _codec_size_options,
)
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.multimodal.video_codec import codec_plan

FACTOR = 32  # patch 16 x merge 2
VIDEO, START, END = 9, 7, 8


def test_size_options_keep_aspect_and_end_dense():
    options = _codec_size_options(256, 480, FACTOR)
    assert (options[-1].height, options[-1].width) == (256, 480)
    tokens = [o.tokens for o in options]
    assert tokens == sorted(tokens)
    assert options[-1].tokens == (256 // FACTOR) * (480 // FACTOR)
    for o in options:
        assert o.height % FACTOR == 0 and o.width % FACTOR == 0
        assert o.height <= 256 and o.width <= 480
    assert len({(o.height, o.width) for o in options}) == len(options)


def test_plan_on_qwen_geometry_stays_within_budget():
    rng = np.random.default_rng(0)
    options = _codec_size_options(256, 480, FACTOR)
    frames = 128
    scores = rng.random((frames, 16, 16)).astype(np.float32)
    idx = list(range(0, frames * 10, 10))
    dense = options[-1].tokens * (frames // 2)
    for keep in (0.25, 0.5, 0.75):
        plan = codec_plan(scores, idx, [0, 300, 600], options, keep, tubelet=2)
        assert len(plan.sizes) == frames // 2
        assert plan.tokens <= round(keep * options[-1].tokens) * (frames // 2)
        assert plan.tokens >= 0.9 * keep * dense
        assert sum(s == options[-1] for s in plan.sizes) >= (frames // 2) // 16


def test_fields_config_sums_tubelet_rows():
    info = SimpleNamespace(
        get_hf_config=lambda: SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2)
        )
    )
    proc = SimpleNamespace(info=info)
    grid = torch.tensor([[3, 16, 30], [2, 8, 8]])
    rows = torch.tensor([[16, 30], [8, 14], [16, 30], [8, 8], [8, 8]])
    patches = int(rows.prod(-1).sum())
    hf_inputs = BatchFeature(
        {
            "pixel_values_videos": torch.zeros(patches, 4),
            "video_grid_thw": grid,
            "video_tubelet_hw": rows,
            "timestamps": [[0.5, 1.5, 2.5], [0.5, 1.5]],
        }
    )
    fields = Qwen3VLMultiModalProcessor._get_mm_fields_config(proc, hf_inputs, {})
    pv = fields["pixel_values_videos"].field
    hw = fields["video_tubelet_hw"].field
    assert isinstance(pv, MultiModalFlatField)
    assert isinstance(hw, MultiModalFlatField)

    def length(sl) -> int:
        first = sl[0] if isinstance(sl, tuple) else sl
        return first.stop - first.start

    assert [length(sl) for sl in pv.slices] == [16 * 30 + 8 * 14 + 16 * 30, 64 + 64]
    assert [length(sl) for sl in hw.slices] == [3, 2]


def _video_feature(grid, rows, offset, length):
    data = {
        "video_grid_thw": MultiModalFieldElem(
            data=torch.tensor(grid), field=MultiModalFieldConfig.batched("video").field
        )
    }
    if rows is not None:
        data["video_tubelet_hw"] = MultiModalFieldElem(
            data=torch.tensor(rows), field=MultiModalFieldConfig.batched("video").field
        )
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(data),
        modality="video",
        identifier="v",
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def test_mrope_positions_follow_tubelet_rows():
    rows = [[4, 6], [2, 2], [4, 4]]  # patches; merge 2 -> (2,3), (1,1), (2,2)
    tokens = []
    for h, w in rows:
        tokens += [100, START] + [VIDEO] * ((h // 2) * (w // 2)) + [END]
    prompt = [1, 2] + tokens + [3]
    feat = _video_feature([3, 4, 6], rows, offset=2, length=len(tokens))
    config = SimpleNamespace(
        video_token_id=VIDEO,
        vision_start_token_id=START,
        vision_end_token_id=END,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    yielded = list(
        Qwen3VLForConditionalGeneration._iter_mm_grid_hw(
            prompt, [feat], VIDEO, START, END, spatial_merge_size=2
        )
    )
    assert [(h, w, n) for _, h, w, n in yielded] == [(2, 3, 6), (1, 1, 1), (2, 2, 4)]
    positions, _ = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        prompt, [feat], config
    )
    assert positions.shape == (3, len(prompt))
    # The (1, 1) tubelet's token sits at one spot; the next tubelet spans 2x2.
    start = 2 + 2 + 6 + 1 + 2
    assert positions[1, start].item() == positions[2, start].item()

    # Without rows the same uniform grid gives the stock positions.
    uniform = [[4, 6]] * 3
    tokens_u = []
    for _ in uniform:
        tokens_u += [100, START] + [VIDEO] * 6 + [END]
    prompt_u = [1, 2] + tokens_u + [3]
    a, _ = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        prompt_u, [_video_feature([3, 4, 6], None, 2, len(tokens_u))], config
    )
    b, _ = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        prompt_u, [_video_feature([3, 4, 6], uniform, 2, len(tokens_u))], config
    )
    assert torch.equal(a, b)
