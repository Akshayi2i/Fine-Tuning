"""Before batch.share_page_reading is turned on: does the real model, on this GPU, give
each question the same result with its window's pages shared as with its pages read again?

The same comparison as tests/test_shared_pages_model.py, with what a laptop does not
have: the trained model's weights, flash-attention's own kernel, 16-bit numbers.

It reads the windows a benchmark with share_page_reading on has staged:

    python -m training.train --corpus <v> --out-version <v> --benchmark-steps 30
    python scripts/check_shared_pages.py --data <staging>/benchmarks/policy/<v>/data/train

For a few windows, the longest among them, it compares each question's loss, and the
gradient of two layers, read both ways. 16-bit kernels never agree to the last digit,
so it also reads every question alone with PyTorch's attention instead: that
difference is what the arithmetic alone does, and shared pages may not do much more.

Exit code 0 = PASS, 1 = FAIL (leave share_page_reading off).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: Shared reading may differ from reading alone by this many times what two kernels differ by ...
NOISE_FACTOR = 3.0
#: ... or by this much loss per answer token, whichever is more.
LOSS_FLOOR = 0.005
#: How alike the two gradients must point (1 = the same).
GRADIENT_COSINE = 0.99


def verdict(questions: list[dict[str, float]], cosines: list[float]) -> tuple[bool, dict[str, float]]:
    """PASS or not, and the numbers it rests on."""
    shared = max(abs(q["shared"] - q["alone"]) for q in questions)
    noise = max(abs(q["other_kernel"] - q["alone"]) for q in questions)
    numbers = {"largest_loss_difference": shared, "two_kernels_differ_by": noise,
               "allowed": max(LOSS_FLOOR, NOISE_FACTOR * noise), "lowest_gradient_cosine": min(cosines)}
    return shared <= numbers["allowed"] and min(cosines) >= GRADIENT_COSINE, numbers


def pick_windows(sizes: list[int], characters: list[int], count: int) -> list[int]:
    """The longest window with several questions, then the first ones of the run that have several."""
    several = [w for w, size in enumerate(sizes) if size > 1]
    if not several:
        raise SystemExit("no window of this data holds more than one question: nothing to check")
    longest = max(several, key=lambda w: characters[w])
    return [longest, *[w for w in several if w != longest][:max(0, count - 1)]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="the directory with run_order.jsonl and run_windows.json")
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--model", help="default: the pinned base model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args(argv)

    import torch
    from swift.llm import get_model_tokenizer, get_template, to_device
    from swift.llm.template.template.qwen import Qwen3VLTemplate

    from common.config import base_model_config, base_model_dir, base_model_source
    from common.logging_setup import reassert
    from training.swift_plugins import fideon_shared_pages as shared_pages
    from training.train import _pixel_budget

    reassert()
    os.environ.update(_pixel_budget())          # pages at the size the run reads them
    sizes = json.loads((args.data / "run_windows.json").read_text(encoding="utf-8"))
    lines = [line for line in (args.data / "run_order.jsonl").read_bytes().split(b"\n") if line.strip()]
    starts = [0]
    for size in sizes:
        starts.append(starts[-1] + size)
    # Without its images' tokens, which is close enough to choose by.
    characters = [sum(len(line) for line in lines[starts[w]:starts[w + 1]]) for w in range(len(sizes))]
    chosen = pick_windows(sizes, characters, args.windows)

    revision = None if args.model or base_model_dir() else base_model_config()["model"]["revision"]
    model, processor = get_model_tokenizer(args.model or base_model_source(), model_type="qwen3_vl",
                                           torch_dtype=getattr(torch, args.dtype), attn_impl="flash_attn", use_hf=True,
                                           revision=revision, device_map=args.device)
    template = get_template(processor.model_meta.template, processor)
    template.set_mode("train")
    template.padding_free, template.model = True, model
    shared_pages.patch_attention()
    shared_pages.patch_template(Qwen3VLTemplate)
    model.train()
    model.requires_grad_(False)
    layers = model.model.language_model.layers
    watched = [layers[0].self_attn.v_proj.weight, layers[-1].self_attn.q_proj.weight]
    for weight in watched:
        weight.requires_grad_(True)
    model.gradient_checkpointing_enable({"use_reentrant": False})
    text = model.model.language_model.config

    def read(rows: list[dict[str, Any]], *, backward: bool = True) -> tuple[list[float], float]:
        """Each row's loss per answer token, and the seconds it took; gradients add up in ``watched``."""
        answers = [sum(label != -100 for label in row["labels"]) for row in rows]
        inputs = to_device(template.data_collator([dict(row) for row in rows]), args.device)
        places = inputs.pop("text_position_ids")
        if text._attn_implementation != "flash_attention_2":
            # This attention builds its mask from the text positions, the first of four rows; given the
            # image positions alone it takes a page's repeated ones for the start of another text.
            inputs["position_ids"] = torch.cat([places[None], inputs["position_ids"]])
        labels = inputs.pop("labels")[0]
        at = (labels != -100).nonzero()[:, 0]
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.monotonic()
        with torch.set_grad_enabled(backward):
            logits = model(**inputs, logits_to_keep=at - 1, use_cache=False).logits[0].float()
            loss = torch.nn.functional.cross_entropy(logits, labels[at], reduction="none")
            if backward:
                loss.sum().backward()
        each = [part.mean().item() for part in loss.detach().split(answers)]
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        return each, time.monotonic() - started

    def gradients() -> list[Any]:
        out = [weight.grad.float().flatten().clone() for weight in watched]
        for weight in watched:
            weight.grad = None
        return out

    questions, cosines, seconds = [], [], {"apart": 0.0, "shared": 0.0}
    for number, window in enumerate([chosen[0], *chosen]):          # the first one twice: the GPU warms up on it
        rows = [template.encode(json.loads(line), return_length=True) for line in lines[starts[window]:starts[window + 1]]]
        alone, apart_seconds = [], 0.0
        for row in rows:
            [loss], took = read([row])
            alone.append(loss)
            apart_seconds += took
        apart = gradients()
        together, shared_seconds = read([{**row, shared_pages.IN_WINDOW: True} for row in rows])
        joined = gradients()
        if not number:
            continue
        text._attn_implementation = "sdpa"
        # One text each: no packed lengths to keep apart, and no mask needed beyond the causal one.
        other = [read([row], backward=False)[0][0] for row in rows]
        text._attn_implementation = "flash_attention_2"
        seconds["apart"] += apart_seconds
        seconds["shared"] += shared_seconds
        cosines += [torch.nn.functional.cosine_similarity(a, b, dim=0).item() for a, b in zip(apart, joined, strict=True)]
        for q, (a, b, c) in enumerate(zip(alone, together, other, strict=True)):
            questions.append({"alone": a, "shared": b, "other_kernel": c})
            print(f"window {window} question {q + 1}/{len(rows)}: alone {a:.5f}  shared {b:.5f}  other kernel {c:.5f}")
    passed, numbers = verdict(questions, cosines)
    print(json.dumps({"passed": passed, **numbers, "questions": len(questions), "seconds": seconds,
                      "shared_time_over_apart": round(seconds["shared"] / seconds["apart"], 3)}, indent=2))
    print("PASS: questions read the same with their pages shared" if passed else
          "FAIL: leave batch.share_page_reading off")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
