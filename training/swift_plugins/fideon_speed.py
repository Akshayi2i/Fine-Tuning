"""ms-swift plugin: the training speed settings (``speed`` in configs/training/unified.yaml).

Time changes 7-10 of the cycle 3 review, adopted 2026-12-17
(Documentation/decisions/2026-12-17-adopt-all-16-time-changes.md). Loaded with
``--external_plugins`` when any of them is on; :data:`SETTINGS_ENV` names which. ms-swift imports
plugins while it reads its arguments (swift/llm/argument/base_args/base_args.py), before the model
is built, so the class patches below are in place when it is.

- **7, ``lora_inputs_16bit``.** PEFT turns each LoRA layer's input from 16-bit to its adapter's
  32-bit before dropout (peft/tuners/lora/layer.py, ``_cast_input_dtype``), and the trainer's bf16
  autocast turns it back for the multiplication. Under autocast the input is left 16-bit: the
  multiplication is the one it was, dropout runs on the 16-bit numbers. Outside autocast PEFT's
  own cast still runs, so nothing can meet a weight of another type.
- **8, ``recompute_only_what_memory_needs``.** With gradient checkpointing every text layer is
  read twice. Before each training step this keeps as many layers' work as fit under
  ``memory_limit_share`` of the card and recomputes only the rest (:class:`RecomputePlan`): the
  same numbers, kept instead of computed again. What a step costs is measured on the card, step by
  step, never assumed.
- **9, ``liger_kernel``.** Liger's RoPE and RMSNorm kernels for Qwen3-VL. Not ms-swift's
  ``use_liger_kernel``: for qwen3_vl ms-swift 3.12.6 applies the Qwen2.5-VL patch
  (swift/llm/train/tuner.py), and the trainer's own switch also replaces the model's forward with
  Liger's fused loss, which our answers-only logits do not go through.
- **10, ``cache_vision_positions``.** The vision tower's position tables (``fast_pos_embed_interpolate``
  built in Python lists on the CPU, ``rot_pos_emb``) depend only on a page's grid and the frozen
  position weights: built once per page size and reused, the values exactly the ones built again.

Self-contained: ms-swift imports this file by path.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import torch

SETTINGS_ENV = "FIDEON_SPEED"          # training.speed.SETTINGS_ENV

#: Bytes a text layer keeps per token for its backward pass beyond the input a recomputed layer keeps,
#: MEASURED on one real-size Qwen3-VL-8B layer with LoRA and dropout (night review 2026-12-16, 02, mem.py):
#: 290 KiB with the 16-bit LoRA inputs, 399 without. The starting estimate only: the plan raises it to
#: what the card shows.
KEPT_KIB_PER_TOKEN = {True: 290, False: 399}

#: Page sizes whose vision position tables are kept (24,126 cycle-3 training pages come in 27 sizes).
VISION_SIZES_KEPT = 32

#: The kept tables, by method: page grid (and the weight's identity) -> table.
VISION_CACHES: dict[str, OrderedDict] = {}


def say(message: str) -> None:
    print(f"[fideon speed] {message}", flush=True)


# --------------------------------------------------------------------------------------------- 7


LORA_CASTS = {"kept_16bit": 0, "cast": 0}
#: Calls after which the counts are printed once (36 layers x 7 LoRA layers = 252 a forward pass).
LORA_CASTS_REPORTED_AT = 2_000


def patch_lora_input_cast() -> None:
    """Leave a LoRA input 16-bit under autocast instead of turning it 32-bit (change 7)."""
    from peft.tuners.lora.layer import LoraLayer

    original = getattr(LoraLayer, "_cast_input_dtype", None)
    if original is None:
        raise RuntimeError("speed.lora_inputs_16bit: this PEFT has no LoraLayer._cast_input_dtype (PEFT >= 0.15 "
                           "has); set it false")
    if getattr(original, "fideon", False):
        return

    def _cast_input_dtype(self: Any, x: Any, dtype: torch.dtype) -> Any:
        keep = (isinstance(x, torch.Tensor) and dtype == torch.float32 and x.dtype in (torch.bfloat16, torch.float16)
                and torch.is_autocast_enabled(x.device.type))
        LORA_CASTS["kept_16bit" if keep else "cast"] += 1
        if sum(LORA_CASTS.values()) == LORA_CASTS_REPORTED_AT:
            # The proof on the pod that it acts: 0 kept means the trainer runs without autocast.
            say(f"LoRA inputs, first {LORA_CASTS_REPORTED_AT}: {LORA_CASTS['kept_16bit']} kept 16-bit, "
                f"{LORA_CASTS['cast']} cast by PEFT")
        return x if keep else original(self, x, dtype)

    _cast_input_dtype.fideon = True          # type: ignore[attr-defined]
    LoraLayer._cast_input_dtype = _cast_input_dtype


# --------------------------------------------------------------------------------------------- 8


class RecomputePlan:
    """How many text layers a step keeps instead of recomputing, from what the card has shown.

    A step's peak above what was held before it (weights, optimizer, gradients so far) is modelled as
    ``tokens x (per_token + kept x per_kept_layer)``: ``per_token`` what a step costs with every layer
    recomputed, ``per_kept_layer`` what each kept layer adds. Both are the largest seen so far, each
    step's own measurement raising them (never lowering), and ``per_kept_layer`` starts at the
    measured :data:`KEPT_KIB_PER_TOKEN`. The first step keeps none: it measures ``per_token``.
    """

    def __init__(self, layers: int, limit_bytes: float, per_kept_layer: float) -> None:
        self.layers, self.limit, self.per_kept_layer = int(layers), float(limit_bytes), float(per_kept_layer)
        self.per_token: float | None = None

    def choose(self, tokens: int, held: float) -> int:
        if self.per_token is None or tokens <= 0:
            return 0
        room = self.limit - held - tokens * self.per_token
        return max(0, min(self.layers, int(room // (tokens * self.per_kept_layer))))

    def observe(self, tokens: int, kept: int, held: float, peak: float) -> None:
        if tokens <= 0:
            return
        per = max(0.0, peak - held) / tokens
        if kept == 0:
            self.per_token = per if self.per_token is None else max(self.per_token, per)
        elif self.per_token is not None:
            self.per_kept_layer = max(self.per_kept_layer, (per - self.per_token) / kept)


#: The highest memory the card reserved, kept across the plan's per-step peak resets, so ms-swift's
#: ``memory(GiB)`` (swift/trainers/callback.py, the benchmark's peak) still reports the run's.
RESERVED_PEAK = {"bytes": 0}


def _text_tokens(kwargs: dict[str, Any]) -> int:
    embeds = kwargs.get("inputs_embeds")
    if isinstance(embeds, torch.Tensor):
        return int(embeds.shape[0] * embeds.shape[1]) if embeds.dim() == 3 else int(embeds.shape[0])
    ids = kwargs.get("input_ids")
    return int(ids.numel()) if isinstance(ids, torch.Tensor) else 0


def patch_layer_recompute(limit_share: float, lora_inputs_16bit: bool) -> None:
    """Keep the work of as many text layers as memory allows, recompute the rest (change 8)."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    forward = Qwen3VLTextModel.forward
    if getattr(forward, "fideon", False):
        return
    state: dict[str, Any] = {"plan": None, "pending": None, "said": set()}

    def planned_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        layers = list(self.layers)
        checkpointed = getattr(self, "_fideon_checkpointed", None)
        if checkpointed is None and self.training:
            checkpointed = self._fideon_checkpointed = all(getattr(layer, "gradient_checkpointing", False)
                                                          for layer in layers)
        # Where the model is, not whether the machine has a GPU: a model on the CPU of a GPU machine has no CUDA
        # memory to plan by (the GPU-only memory calls below refuse a CPU device).
        device = next(self.parameters()).device
        if not (self.training and torch.is_grad_enabled() and checkpointed and device.type == "cuda"):
            return forward(self, *args, **kwargs)
        if state["plan"] is None:
            total = torch.cuda.get_device_properties(device).total_memory
            state["plan"] = RecomputePlan(len(layers), limit_share * total,
                                          KEPT_KIB_PER_TOKEN[bool(lora_inputs_16bit)] * 1024)
            say(f"layers recomputed only as memory needs: {len(layers)} layers, limit "
                f"{limit_share * total / 2**30:.1f} GiB of {total / 2**30:.1f}")
        plan: RecomputePlan = state["plan"]
        RESERVED_PEAK["bytes"] = max(RESERVED_PEAK["bytes"], torch.cuda.max_memory_reserved(device))
        if state["pending"] is not None:
            tokens, kept, held = state["pending"]
            plan.observe(tokens, kept, held, torch.cuda.max_memory_allocated(device))
        tokens, held = _text_tokens(kwargs), float(torch.cuda.memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
        kept = plan.choose(tokens, held)
        for number, layer in enumerate(layers):
            layer.gradient_checkpointing = number >= kept
        state["pending"] = (tokens, kept, held)
        if kept not in state["said"] and len(state["said"]) < 8:
            state["said"].add(kept)
            say(f"a step of {tokens} tokens keeps {kept} of {len(layers)} layers (held {held / 2**30:.1f} GiB)")
        return forward(self, *args, **kwargs)

    planned_forward.fideon = True          # type: ignore[attr-defined]
    Qwen3VLTextModel.forward = planned_forward
    _report_true_peak()


def _report_true_peak() -> None:
    """ms-swift's logged peak, with the peaks the plan reset (it resets the card's per step)."""
    try:
        from swift.trainers import callback
    except ImportError:          # the CPU tests, which have no ms-swift trainer to log
        return
    own = callback.get_max_reserved_memory
    if getattr(own, "fideon", False):
        return

    def get_max_reserved_memory() -> float:
        return max(float(own()), RESERVED_PEAK["bytes"] / 1024**3)

    get_max_reserved_memory.fideon = True          # type: ignore[attr-defined]
    callback.get_max_reserved_memory = get_max_reserved_memory


# --------------------------------------------------------------------------------------------- 9


def apply_liger() -> None:
    """Liger's RoPE and RMSNorm for Qwen3-VL, nothing else (change 9)."""
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3_vl

    apply_liger_kernel_to_qwen3_vl(rope=True, rms_norm=True, swiglu=False, cross_entropy=False,
                                   fused_linear_cross_entropy=False)
    say("Liger kernels: RoPE and RMSNorm (no fused loss)")


# --------------------------------------------------------------------------------------------- 10


def _per_page(method: Callable[..., torch.Tensor], cache: OrderedDict, kept: int,
              weight: Callable[[Any], torch.Tensor]) -> Callable[..., torch.Tensor]:
    """``method(self, grid_thw)`` built page by page, each page's part kept by its grid."""

    def cached(self: Any, grid_thw: torch.Tensor) -> torch.Tensor:
        frozen = weight(self)
        if frozen.requires_grad:          # a trained table changes every step: nothing to keep
            return method(self, grid_thw)
        parts = []
        for grid in grid_thw:
            key = (tuple(int(n) for n in grid.tolist()), frozen.device, frozen.dtype, frozen.data_ptr(),
                   frozen._version)
            part = cache.get(key)
            if part is None:
                part = method(self, grid[None]).detach()
                cache[key] = part
                while len(cache) > kept:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(key)
            parts.append(part)
        return torch.cat(parts) if len(parts) != 1 else parts[0]

    cached.fideon = True          # type: ignore[attr-defined]
    return cached


def patch_vision_positions(kept: int = VISION_SIZES_KEPT) -> None:
    """Build the vision tower's position tables once per page size (change 10)."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    if getattr(Qwen3VLVisionModel.fast_pos_embed_interpolate, "fideon", False):
        return
    VISION_CACHES.update(fast_pos_embed_interpolate=OrderedDict(), rot_pos_emb=OrderedDict())
    Qwen3VLVisionModel.fast_pos_embed_interpolate = _per_page(
        Qwen3VLVisionModel.fast_pos_embed_interpolate, VISION_CACHES["fast_pos_embed_interpolate"], kept,
        lambda self: self.pos_embed.weight)
    Qwen3VLVisionModel.rot_pos_emb = _per_page(
        Qwen3VLVisionModel.rot_pos_emb, VISION_CACHES["rot_pos_emb"], kept, lambda self: self.rotary_pos_emb.inv_freq)


# ---------------------------------------------------------------------------------------------


def install(settings: dict[str, Any]) -> None:
    if settings.get("liger_kernel"):
        apply_liger()
    if settings.get("lora_inputs_16bit"):
        patch_lora_input_cast()
        say("LoRA inputs kept 16-bit under autocast")
    if settings.get("recompute_only_what_memory_needs"):
        patch_layer_recompute(float(settings["memory_limit_share"]), bool(settings.get("lora_inputs_16bit")))
    if settings.get("cache_vision_positions"):
        patch_vision_positions()
        say("vision position tables built once per page size")


if os.environ.get(SETTINGS_ENV):
    install(json.loads(os.environ[SETTINGS_ENV]))
