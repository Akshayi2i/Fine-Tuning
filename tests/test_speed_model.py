"""Time changes 7, 8 and 10 (training/swift_plugins/fideon_speed.py) on a small random Qwen3-VL.

transformers' and PEFT's own code on the CPU: what each change claims is checked against the
same model run as it was. The card's own kernels, memory and Liger (change 9) need a GPU: the pod
checks in Documentation/POD_SESSION_CYCLE3_COMMANDS.md. Skipped where torch, transformers and
peft are not installed.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from training.swift_plugins import fideon_speed as S  # noqa: E402


@pytest.fixture
def originals():
    """Every class attribute the plugin patches, put back after each test."""
    from peft.tuners.lora.layer import LoraLayer
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel, Qwen3VLVisionModel

    kept = {
        (LoraLayer, "_cast_input_dtype"): LoraLayer.__dict__.get("_cast_input_dtype"),
        (Qwen3VLTextModel, "forward"): Qwen3VLTextModel.__dict__["forward"],
        (Qwen3VLVisionModel, "fast_pos_embed_interpolate"): Qwen3VLVisionModel.__dict__["fast_pos_embed_interpolate"],
        (Qwen3VLVisionModel, "rot_pos_emb"): Qwen3VLVisionModel.__dict__["rot_pos_emb"],
    }
    yield
    for (owner, name), value in kept.items():
        if value is None:
            if name in owner.__dict__:
                delattr(owner, name)
        else:
            setattr(owner, name, value)


def small_model():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(0)
    config = Qwen3VLConfig(
        text_config={"vocab_size": 160, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 4,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                     "rope_scaling": {"rope_type": "default", "mrope_section": [4, 2, 2], "mrope_interleaved": True}},
        vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 48, "num_heads": 2, "out_hidden_size": 64,
                       "patch_size": 4, "num_position_embeddings": 64, "deepstack_visual_indexes": [0, 1]},
        image_token_id=151, vision_start_token_id=152, vision_end_token_id=153, attn_implementation="sdpa")
    return Qwen3VLForConditionalGeneration(config)


# ------------------------------------------------------------------------------------- 10


GRIDS = torch.tensor([[1, 4, 6], [1, 4, 4], [1, 4, 6], [1, 6, 8]])


def test_position_tables_built_once_per_page_size_equal_those_built_again(originals):
    vision = small_model().model.visual.requires_grad_(False)
    plain_pos = vision.fast_pos_embed_interpolate(GRIDS)
    plain_rot = vision.rot_pos_emb(GRIDS)
    S.patch_vision_positions()
    for _ in range(2):          # built, then taken from what was kept
        assert torch.equal(vision.fast_pos_embed_interpolate(GRIDS), plain_pos)
        assert torch.equal(vision.rot_pos_emb(GRIDS), plain_rot)
    assert torch.equal(vision.fast_pos_embed_interpolate(GRIDS[1:2]), plain_pos[24:40])


def test_a_trained_position_table_is_never_kept(originals):
    vision = small_model().model.visual
    S.patch_vision_positions()
    first = vision.fast_pos_embed_interpolate(GRIDS[:1])
    with torch.no_grad():
        vision.pos_embed.weight.add_(1.0)
    assert not torch.equal(vision.fast_pos_embed_interpolate(GRIDS[:1]), first)


def test_a_changed_frozen_table_is_read_again(originals):
    vision = small_model().model.visual.requires_grad_(False)
    S.patch_vision_positions()
    first = vision.fast_pos_embed_interpolate(GRIDS[:1])
    with torch.no_grad():
        vision.pos_embed.weight.add_(1.0)          # an in-place change moves the weight's version
    again = vision.fast_pos_embed_interpolate(GRIDS[:1])
    assert not torch.equal(again, first)


def test_the_kept_tables_are_capped(originals):
    vision = small_model().model.visual.requires_grad_(False)
    S.patch_vision_positions(kept=2)
    plain = [[1, 4, 4], [1, 4, 6], [1, 6, 8], [1, 8, 8]]
    for grid in plain:
        vision.fast_pos_embed_interpolate(torch.tensor([grid]))
    assert len(S.VISION_CACHES["fast_pos_embed_interpolate"]) == 2


# -------------------------------------------------------------------------------------- 7


def lora_layer(dropout: float):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1)
    base = torch.nn.Sequential(torch.nn.Linear(16, 16)).to(torch.bfloat16)
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=["0"]))
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param)          # a fresh B is zero, which would hide any difference
    return model


def read(model, x):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return model(x)


def test_lora_inputs_stay_16bit_under_autocast_with_the_same_answer_without_dropout(originals):
    model = lora_layer(0.0)
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    before = read(model, x)
    S.patch_lora_input_cast()
    S.LORA_CASTS.update(kept_16bit=0, cast=0)
    after = read(model, x)
    assert S.LORA_CASTS["kept_16bit"] == 1 and S.LORA_CASTS["cast"] == 0
    assert torch.equal(after, before)


def test_lora_inputs_are_cast_as_before_outside_autocast(originals):
    model = lora_layer(0.0)
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    S.patch_lora_input_cast()
    S.LORA_CASTS.update(kept_16bit=0, cast=0)
    model(x)          # no autocast: PEFT's cast is what lets a 16-bit input meet a 32-bit adapter
    assert S.LORA_CASTS == {"kept_16bit": 0, "cast": 1}


def test_with_dropout_the_difference_is_16bit_rounding(originals):
    model = lora_layer(0.1)
    model.train()
    x = torch.randn(64, 16, dtype=torch.bfloat16)
    torch.manual_seed(5)
    before = read(model, x).float()
    S.patch_lora_input_cast()
    torch.manual_seed(5)
    after = read(model, x).float()
    gap = (after - before).abs().max() / before.abs().max()
    assert 0 <= float(gap) < 0.02          # night review 02 measured at most 0.7% on a real-size layer


def test_patching_twice_patches_once(originals):
    from peft.tuners.lora.layer import LoraLayer

    S.patch_lora_input_cast()
    first = LoraLayer._cast_input_dtype
    S.patch_lora_input_cast()
    assert LoraLayer._cast_input_dtype is first


# -------------------------------------------------------------------------------------- 8


def text_gradients(kept_layers: int):
    """Gradients of a step with every layer checkpointed but the first ``kept_layers``."""
    model = small_model().train()
    model.gradient_checkpointing_enable({"use_reentrant": False})
    layers = model.model.language_model.layers
    for number, layer in enumerate(layers):
        layer.gradient_checkpointing = number >= kept_layers
    torch.manual_seed(3)
    ids = torch.randint(1, 140, (1, 24))
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("kept", [1, 2, 4])
def test_layers_kept_instead_of_recomputed_give_the_same_gradients(kept):
    every = text_gradients(0)
    some = text_gradients(kept)
    assert every.keys() == some.keys()
    assert all(torch.equal(every[name], some[name]) for name in every)


def test_the_plan_keeps_none_until_a_step_is_measured_then_what_fits():
    gib = 2**30
    plan = S.RecomputePlan(layers=36, limit_bytes=100 * gib, per_kept_layer=290 * 1024)
    assert plan.choose(10_000, held=20 * gib) == 0
    plan.observe(10_000, kept=0, held=20 * gib, peak=30 * gib)          # 1 GiB per 1,000 tokens recomputed
    room = 100 * gib - 20 * gib - 10_000 * plan.per_token
    assert plan.choose(10_000, held=20 * gib) == min(36, int(room // (10_000 * 290 * 1024)))
    assert plan.choose(80_000, held=20 * gib) == 0          # a step too long to spare a layer


def test_the_plan_learns_a_costlier_layer_and_never_unlearns_it():
    gib = 2**30
    plan = S.RecomputePlan(layers=36, limit_bytes=100 * gib, per_kept_layer=100 * 1024)
    plan.observe(10_000, kept=0, held=0, peak=10 * gib)
    plan.observe(10_000, kept=10, held=0, peak=10 * gib + 10 * 10_000 * 500 * 1024)
    assert plan.per_kept_layer == pytest.approx(500 * 1024)
    plan.observe(10_000, kept=10, held=0, peak=10 * gib)          # a cheaper step lowers nothing
    assert plan.per_kept_layer == pytest.approx(500 * 1024)
    plan.observe(10_000, kept=0, held=0, peak=12 * gib)
    assert plan.per_token == pytest.approx(12 * gib / 10_000)


def test_without_a_gpu_the_layers_are_left_as_the_trainer_set_them(originals):
    model = small_model().train()
    model.gradient_checkpointing_enable({"use_reentrant": False})
    S.patch_layer_recompute(0.85, lora_inputs_16bit=True)
    ids = torch.randint(1, 140, (1, 12))
    model(input_ids=ids, labels=ids).loss.backward()
    assert all(layer.gradient_checkpointing for layer in model.model.language_model.layers)


def test_text_tokens_come_from_the_embeddings_the_model_is_given():
    assert S._text_tokens({"inputs_embeds": torch.zeros(1, 37, 8)}) == 37
    assert S._text_tokens({"input_ids": torch.zeros(1, 12, dtype=torch.long)}) == 12
    assert S._text_tokens({}) == 0


# -------------------------------------------------------------------------------------- 9


def test_liger_is_asked_for_rope_and_rmsnorm_only(monkeypatch):
    import sys
    import types

    asked = {}
    fake = types.ModuleType("liger_kernel.transformers")
    fake.apply_liger_kernel_to_qwen3_vl = lambda **kwargs: asked.update(kwargs)
    monkeypatch.setitem(sys.modules, "liger_kernel", types.ModuleType("liger_kernel"))
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", fake)
    S.apply_liger()
    assert asked == {"rope": True, "rms_norm": True, "swiglu": False, "cross_entropy": False,
                     "fused_linear_cross_entropy": False}


def test_install_applies_only_what_is_on(originals, monkeypatch):
    done = []
    for name in ("apply_liger", "patch_lora_input_cast", "patch_layer_recompute", "patch_vision_positions"):
        monkeypatch.setattr(S, name, lambda *a, _n=name, **k: done.append(_n))
    S.install({"lora_inputs_16bit": True, "recompute_only_what_memory_needs": False, "liger_kernel": False,
               "cache_vision_positions": True})
    assert done == ["patch_lora_input_cast", "patch_vision_positions"]
