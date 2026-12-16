# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Codec-aware video resolution: motion read, tubelet plan, variable EVS."""

import io

import numpy as np
import pytest
import torch

from vllm.multimodal.video_codec import (
    CODEC_METADATA_KEY,
    CodecResolutionConfig,
    SizeOption,
    attach_codec_motion,
    codec_plan,
    get_codec_motion,
    read_motion,
)
from vllm.multimodal.video_codec.evs import (
    retained_tokens_count,
    variable_retention_mask,
)
from vllm.multimodal.video_codec.plan import keyframe_tubelets, size_multipliers
from vllm.multimodal.video_prune.evs import compute_retention_mask


def _square_options(max_units: int = 16, unit: int = 32) -> list[SizeOption]:
    return [SizeOption(n * unit, n * unit, n * n) for n in range(1, max_units + 1)]


def _encode_clip(codec: str, num_frames: int = 48, gop: int = 12) -> bytes:
    """A small synthetic clip: a square moving over a still background, then
    a cut to a different scene. Encoded here only to have a test stream."""
    av = pytest.importorskip("av")
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream(codec, rate=24)
        ctx = stream.codec_context
        ctx.width, ctx.height, ctx.pix_fmt = 128, 96, "yuv420p"
        ctx.gop_size = gop
        if codec == "libx264":
            ctx.options = {"bf": "0", "sc_threshold": "0"}
        ramp = np.linspace(0, 200, 128, dtype=np.uint8)
        background = np.broadcast_to(ramp[None, :, None], (96, 128, 3)).copy()
        other = background[:, ::-1].copy()
        yy, xx = np.mgrid[0:32, 0:32]
        square = (((yy // 4 + xx // 4) % 2) * 255).astype(np.uint8)[..., None]
        for i in range(num_frames):
            img = (background if i < num_frames // 2 else other).copy()
            x = (3 * i) % 96
            img[40:72, x : x + 32] = square
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buf.getvalue()


@pytest.mark.parametrize("codec", ["libx264", "mpeg4"])
def test_read_motion_scores_moving_area(codec: str):
    data = _encode_clip(codec)
    indices = list(range(2, 48, 4))
    motion = read_motion(data, indices, workers=2)
    assert motion.ok, motion.reason
    assert motion.frame_scores is not None
    assert motion.frame_scores.shape == (len(indices), 16, 16)
    assert motion.keyframes[0] == 0
    # The moving square spans rows 40..72 of 96: those units score higher than
    # the still rows above it.
    moving = motion.frame_scores[:, 7:12].mean()
    still = motion.frame_scores[:, 0:5].mean()
    assert moving > still
    # Single-threaded and the deblocking-on decode give the same scores.
    same = read_motion(data, indices, workers=1, fast=False)
    np.testing.assert_allclose(same.frame_scores, motion.frame_scores)


def test_read_motion_unsupported_and_garbage():
    assert read_motion(b"not a video", [0]).status == "error"


def test_plan_stays_within_budget_and_keeps_keyframes():
    rng = np.random.default_rng(0)
    frames = 128
    scores = rng.random((frames, 16, 16)).astype(np.float32)
    indices = list(range(0, frames * 10, 10))
    keyframes = list(range(0, frames * 10, 250))
    options = _square_options()
    for keep in (0.25, 0.5, 0.75, 1.0):
        plan = codec_plan(scores, indices, keyframes, options, keep, tubelet=2)
        assert len(plan.sizes) == frames // 2
        assert plan.tokens <= plan.facts["budget"]
        assert len(plan.keyframe_tubelets) == frames // 2 // 16
        for g in plan.keyframe_tubelets:
            assert plan.sizes[g] == options[-1]
        # The plan uses most of a budget it can reach.
        if keep <= 0.75:
            assert plan.tokens >= 0.9 * plan.facts["budget"]


def test_plan_all_dense_when_every_tubelet_is_a_keyframe():
    scores = np.random.default_rng(1).random((16, 16, 16))
    options = _square_options()
    plan = codec_plan(
        scores, list(range(16)), [0], options, 1.0, tubelet=2, keyframe_every=1
    )
    assert all(size == options[-1] for size in plan.sizes)


def test_plan_rejects_bad_inputs():
    scores = np.zeros((4, 16, 16))
    with pytest.raises(ValueError):
        codec_plan(scores, [0, 1, 2, 3], [0], _square_options(), 0.0)
    with pytest.raises(ValueError):
        codec_plan(scores, [0, 1, 2, 3], [0], _square_options()[::-1], 0.5)


def test_size_multipliers_and_scene_cuts():
    m = size_multipliers(np.array([1.0, 1.0, 4.0, 0.1]))
    assert m.mean() == pytest.approx(1.0)
    assert np.all(size_multipliers(np.zeros(3)) == 1.0)
    # Keyframes every 30 frames plus an extra one at 75: a cut.
    grids = np.zeros((8, 16, 16))
    chosen, info = keyframe_tubelets(
        list(range(0, 160, 10)), [0, 30, 60, 75, 90, 120, 150], 8, 2, 1, grids
    )
    assert info["scene_cuts"] == 1
    assert chosen == [4]  # frame 75 -> first sample at 80 -> position 8 -> tubelet 4


def test_variable_evs_equals_evs_on_equal_grids():
    torch.manual_seed(0)
    T, h, w, d = 6, 4, 7, 16
    embeds = torch.randn(T * h * w, d)
    for q in (0.25, 0.5, 0.75):
        ref = compute_retention_mask(embeds, (T, h, w), spatial_merge_size=1, q=q)
        mask, kept = variable_retention_mask(embeds, [(h, w)] * T, q)
        assert torch.equal(ref, mask)
        assert sum(kept) == int(ref.sum())


def test_variable_evs_on_mixed_grids():
    torch.manual_seed(0)
    grids = [(4, 6), (2, 3), (4, 6), (3, 5)]
    embeds = torch.randn(sum(a * b for a, b in grids), 8)
    mask, kept = variable_retention_mask(embeds, grids, 0.5)
    assert kept[0] == 24  # the first tubelet is always kept
    assert sum(kept) == int(mask.sum()) == retained_tokens_count([24, 6, 24, 15], 0.5)


def test_config_parse_and_metadata_round_trip():
    assert CodecResolutionConfig.parse(None) is None
    assert CodecResolutionConfig.parse({"enabled": False}) is None
    assert CodecResolutionConfig.parse(0.5).keep == 0.5
    assert CodecResolutionConfig.parse({"keep": 0.25, "workers": 2}).workers == 2
    for bad in ({"keep": 0}, {"keep": 1.5}, {"nope": 1}, "x"):
        with pytest.raises(ValueError):
            CodecResolutionConfig.parse(bad)

    data = _encode_clip("libx264")
    metadata = {"frames_indices": [0, 8, 16, 24, 32, 40]}
    attach_codec_motion(data, metadata, CodecResolutionConfig(keep=0.5))
    assert metadata[CODEC_METADATA_KEY]["status"] == "ok"
    codec = get_codec_motion(metadata)
    assert codec is not None
    motion, keep, keyframe_every = codec
    assert keep == 0.5 and keyframe_every == 16
    assert motion.frame_scores.shape == (6, 16, 16)
    # Frames that no longer match the motion read fall back to default sizes.
    metadata["frames_indices"] = [0, 8]
    assert get_codec_motion(metadata) is None


def test_nvdec_stats_score_like_exported_vectors():
    """NVDEC macroblock statistics give the same unit sums as the equivalent
    16 x 16 libavcodec vectors, and intra macroblocks leave area uncovered."""
    from vllm.multimodal.video_codec.motion import (
        frame_number_scan,
        nvdec_block_array,
        sample_windows,
        scores_from_stats,
        unit_stats,
    )

    width, height, cols, rows = 64, 48, 4, 3
    n = cols * rows
    cu_type = np.ones(n, dtype=np.int64)
    cu_type[0] = 0  # intra macroblock
    mv0_x = np.zeros(n, dtype=np.int64)
    mv0_x[5] = 24  # 6 pixels
    stats = {
        "qp_luma": np.full(n, 30),
        "cu_type": cu_type,
        "mv0_x": mv0_x,
        "mv0_y": np.zeros(n, dtype=np.int64),
        "mv1_x": np.array([], dtype=np.int64),
        "mv1_y": np.array([], dtype=np.int64),
    }
    blocks = nvdec_block_array(stats, width)
    assert blocks is not None and len(blocks) == n - 1
    moving = blocks[blocks[:, 4] == 24]
    assert moving[0, 0] == 1 * 16 + 8 and moving[0, 1] == 1 * 16 + 8
    st = unit_stats(blocks, height, width, rows, cols)
    assert st is not None
    assert st[4, 0] == 0  # the intra macroblock is not covered
    assert st[2, 5] == 256 * 24  # area * motion in quarter pixels

    all_intra = dict(stats, cu_type=np.zeros(n, dtype=np.int64))
    assert nvdec_block_array(all_intra, width) is None
    assert nvdec_block_array(dict(stats, cu_type=np.ones(n + 1)), width) is None

    scan = frame_number_scan("h264", width, height, 8, [0])
    windows = sample_windows([0, 4], scan)
    assert windows[0].frames == (0, 1, 2, 3)  # keyframe: look ahead
    per_frame = {j: (None if j == 0 else st) for j in range(8)}
    scores, no_motion = scores_from_stats(
        windows, per_frame, height, width, (rows, cols)
    )
    assert scores.shape == (2, rows, cols) and no_motion == 0
    assert scores[1, 1, 1] > scores[1, 2, 2]  # the moving macroblock


def test_keyframe_aligned_windows_stay_in_gop():
    """With keyframe-aligned sampling a sampled keyframe is scored from itself
    and the frames after it, never from the end of the previous GOP."""
    from vllm.multimodal.video_codec.motion import frame_number_scan, sample_windows

    scan = frame_number_scan("h264", 64, 48, 40, [0, 10, 20])
    default = sample_windows([10, 15], scan)
    aligned = sample_windows([10, 15], scan, keyframe_lookahead_only=True)
    assert default[0].frames == (7, 8, 9, 10, 11, 12, 13)
    assert aligned[0].frames == (10, 11, 12, 13)
    assert default[1].frames == aligned[1].frames == (12, 13, 14, 15)


def test_macroblock_unit_stats_equals_block_path():
    """The macroblock-grid scorer equals `unit_stats` of the block rows."""
    from vllm.multimodal.video_codec.motion import (
        MacroblockStats,
        macroblock_unit_stats,
        nvdec_block_array,
        unit_stats,
    )

    rng = np.random.default_rng(0)
    for width, height, bi in ((80, 48, False), (100, 60, True), (1920, 1080, True)):
        n = ((width + 15) // 16) * ((height + 15) // 16)  # NVDEC's grid
        stats = {
            "cu_type": rng.integers(0, 3, n),
            "mv0_x": rng.integers(-40, 40, n) * rng.integers(0, 2, n),
            "mv0_y": rng.integers(-40, 40, n),
            "mv1_x": rng.integers(-9, 9, n) * rng.integers(0, 2, n) if bi else [],
            "mv1_y": rng.integers(-9, 9, n) * rng.integers(0, 2, n) if bi else [],
        }
        a = unit_stats(nvdec_block_array(stats, width), height, width, 16, 16)
        b = macroblock_unit_stats(
            MacroblockStats.from_parsed(stats), height, width, 16, 16
        )
        assert a is not None and b is not None
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-9)


def test_uniform_mode_is_plain_shrinking_at_the_same_budget():
    """`uniform` reads no motion and gives every tubelet the base size, with
    the left-over tokens spread over the video rather than front-loaded."""
    from vllm.multimodal.video_codec import (
        CodecResolutionConfig,
        SizeOption,
        attach_codec_motion,
        codec_plan,
        get_codec_motion,
    )

    options = [SizeOption(s, s, (s // 32) ** 2) for s in range(64, 512, 32)]
    options.append(SizeOption(512, 512, 256))
    config = CodecResolutionConfig.parse({"keep": 0.5, "uniform": True})
    metadata = attach_codec_motion(b"", {"frames_indices": list(range(128))}, config)
    codec = get_codec_motion(metadata)
    assert codec is not None
    motion, keep, keyframe_every = codec
    assert keyframe_every == 0 and not motion.frame_scores.any()
    plan = codec_plan(
        motion.frame_scores,
        motion.frames_indices,
        motion.keyframes,
        options,
        keep,
        tubelet=2,
        keyframe_every=keyframe_every,
    )
    sides = [s.height for s in plan.sizes]
    assert plan.facts["tokens"] <= plan.facts["budget"]
    assert plan.facts["tokens"] > 0.99 * plan.facts["budget"]
    assert max(sides) - min(sides) == 32 and not plan.keyframe_tubelets
    larger = [g for g, s in enumerate(sides) if s == max(sides)]
    assert larger[-1] - larger[0] > len(sides) // 2  # spread, not front-loaded
