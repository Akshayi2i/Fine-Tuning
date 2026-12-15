"""A window's questions read as one sequence give what each gives read alone.

On a small random Qwen3-VL (transformers' own model code), with flash attention's
arithmetic written out on the CPU: the library itself needs a GPU, where
scripts/check_shared_pages.py makes the same comparison with the real model and
kernel. Skipped where torch and transformers are not installed.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from training.swift_plugins import fideon_shared_pages as P  # noqa: E402

IMAGE, START, END = 151, 152, 153
GRID = torch.tensor([[1, 4, 6], [1, 4, 4]])          # two pages: 6 and 4 image tokens


def cpu_flash(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=True, **_ignored):
    """flash_attn_varlen_func written out: each sequence apart, the causal mask
    aligned to the end (flash-attn 2.1+) when the attended side is the longer one."""
    out = []
    for i in range(len(cu_seqlens_q) - 1):
        a, b = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
        c, d = int(cu_seqlens_k[i]), int(cu_seqlens_k[i + 1])
        assert b - a <= int(max_seqlen_q) and d - c <= int(max_seqlen_k)
        qs, repeat = q[a:b].transpose(0, 1), q.shape[1] // k.shape[1]
        ks, vs = (t[c:d].transpose(0, 1).repeat_interleave(repeat, 0) for t in (k, v))
        seen = torch.ones(b - a, d - c, dtype=torch.bool)
        if causal:
            seen = seen.tril((d - c) - (b - a))
        out.append(torch.nn.functional.scaled_dot_product_attention(qs, ks, vs, attn_mask=seen).transpose(0, 1))
    return torch.cat(out)


@pytest.fixture
def model(monkeypatch):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from transformers import modeling_flash_attention_utils as F
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    plain = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
    monkeypatch.setattr(F, "lazy_import_flash_attention", lambda implementation: (
        (None, cpu_flash, None, None), lambda **kw: {"causal": kw["is_causal"]}))
    torch.manual_seed(0)
    config = Qwen3VLConfig(
        text_config={"vocab_size": 160, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 3,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                     "rope_scaling": {"rope_type": "default", "mrope_section": [4, 2, 2], "mrope_interleaved": True}},
        vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 48, "num_heads": 2, "out_hidden_size": 64,
                       "patch_size": 4, "num_position_embeddings": 64, "deepstack_visual_indexes": [0, 1]},
        image_token_id=IMAGE, vision_start_token_id=START, vision_end_token_id=END, attn_implementation="sdpa")
    built = Qwen3VLForConditionalGeneration(config).double().train()
    built.model.language_model.config._attn_implementation = "flash_attention_2"
    P.patch_attention()
    yield built
    ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = plain


def window(questions=((9, 4), (5, 11), (13, 2)), seed=1):
    """Rows as ms-swift encodes them: the same two pages, then each question's request and answer."""
    draw = torch.Generator().manual_seed(seed)

    def some(n):
        return torch.randint(1, 140, (n,), generator=draw).tolist()

    pages = [*some(7), START, *[IMAGE] * 6, END, *some(12), START, *[IMAGE] * 4, END, *some(8)]
    pixels = torch.randn(int(GRID.prod(-1).sum()), 3 * 2 * 4 * 4, generator=draw, dtype=torch.float64)
    rows = []
    for n, (request, answer) in enumerate(questions):
        asked, told = [141 + n, *some(request - 1)], some(answer)
        ids = [*pages, *asked, *told]
        rows.append({"input_ids": ids, "labels": [-100] * (len(ids) - answer) + told, "length": len(ids),
                     "pixel_values": pixels, "image_grid_thw": GRID})
    return rows


def positions_of(model, row):
    ids = torch.tensor(row["input_ids"])[None]
    three, _ = model.model.get_rope_index(ids, GRID)
    return torch.cat([torch.arange(ids.shape[1])[None, None], three])


def read(model, row, layout=None):
    """The logits before every supervised token, and the summed loss."""
    size = len(row["input_ids"])
    places = row.get("position_ids")
    places = positions_of(model, row) if places is None else places
    arguments = P.attention_arguments(*layout) if layout else {
        "cu_seq_lens_q": torch.tensor([0, size]), "cu_seq_lens_k": torch.tensor([0, size]),
        "max_length_q": size, "max_length_k": size}
    logits = model(input_ids=torch.tensor(row["input_ids"])[None], position_ids=places[1:], use_cache=False,
                   pixel_values=row["pixel_values"], image_grid_thw=row["image_grid_thw"], **arguments).logits[0]
    labels = torch.tensor(row["labels"])
    at = (labels != -100).nonzero()[:, 0]
    picked = logits[at - 1]
    return picked, torch.nn.functional.cross_entropy(picked, labels[at], reduction="sum")


def merge(model, rows):
    merged = P.merge_rows(rows, [positions_of(model, row) for row in rows], IMAGE)
    return merged, merged["_layout"]


def test_every_question_reads_as_it_does_alone_and_teaches_the_same(model):
    rows = window()
    alone = [read(model, row) for row in rows]
    sum(loss for _, loss in alone).backward()
    apart = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    merged, layout = merge(model, rows)
    assert merged["length"] < sum(row["length"] for row in rows) - len(rows[0]["input_ids"])
    logits, loss = read(model, merged, layout)
    loss.backward()

    torch.testing.assert_close(logits, torch.cat([picked for picked, _ in alone]), rtol=1e-9, atol=1e-9)
    grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert apart.keys() == grads.keys() and any("visual" in n for n in grads) and any("q_proj" in n for n in grads)
    # The model's norm layers compute in 32 bits whatever the rest does, so adding the
    # three questions up in another order moves the last digits.
    for name in apart:
        off = (grads[name] - apart[name]).norm() / apart[name].norm().clamp_min(1e-12)
        assert off < 1e-5, f"{name}: the gradient is {off:.1e} off"


def test_the_written_out_kernel_is_the_models_own_attention(model):
    row = window()[0]
    flash, _ = read(model, row)
    model.model.language_model.config._attn_implementation = "eager"
    ids = torch.tensor(row["input_ids"])[None]
    # With the text positions (the first of the four): the mask is made from them.
    logits = model(input_ids=ids, position_ids=positions_of(model, row), use_cache=False,
                   pixel_values=row["pixel_values"], image_grid_thw=GRID).logits[0]
    at = (torch.tensor(row["labels"]) != -100).nonzero()[:, 0]
    torch.testing.assert_close(flash, logits[at - 1], rtol=1e-5, atol=1e-6)


def test_one_question_does_not_reach_another(model):
    rows = window()
    merged, layout = merge(model, rows)
    before, _ = read(model, merged, layout)
    other = window()
    shared = layout[0]
    other[0]["input_ids"][shared + 1:] = [t % 139 + 1 for t in other[0]["input_ids"][shared + 1:]]
    changed, again = merge(model, other)
    after, _ = read(model, changed, again)
    first = sum(label != -100 for label in rows[0]["labels"])
    torch.testing.assert_close(before[first:], after[first:], rtol=1e-12, atol=1e-12)
    assert not torch.allclose(before[:first], after[:first])


def test_the_check_would_notice_questions_that_see_each_other(model):
    rows = window()
    merged, layout = merge(model, rows)
    right, _ = read(model, merged, layout)
    leaking, _ = read(model, merged)          # one plain sequence: question 2 sees question 1
    assert not torch.allclose(right, leaking, atol=1e-4)


def test_checkpointed_layers_get_the_layout_too(model):
    rows = window()
    merged, layout = merge(model, rows)
    plain, loss = read(model, merged, layout)
    loss.backward()
    expected = model.model.language_model.layers[0].self_attn.k_proj.weight.grad.clone()
    for reentrant in (True, False):
        model.zero_grad()
        model.gradient_checkpointing_enable({"use_reentrant": reentrant})
        model.enable_input_require_grads()
        again, loss = read(model, merged, layout)
        loss.backward()
        torch.testing.assert_close(again, plain, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(model.model.language_model.layers[0].self_attn.k_proj.weight.grad, expected,
                                   rtol=1e-9, atol=1e-10)


def test_a_single_question_is_a_window_too(model):
    rows = window()[:1]
    merged, layout = merge(model, rows)
    torch.testing.assert_close(read(model, merged, layout)[0], read(model, rows[0])[0], rtol=1e-9, atol=1e-9)


# --- refusals -----------------------------------------------------------------


def test_the_token_before_an_answer_is_never_shared():
    row = window()[0]
    shared = P.shared_tokens([row, row], IMAGE)          # the same question twice
    assert row["labels"][shared] == -100 and row["labels"][shared + 1] != -100


def test_rows_with_other_pages_are_refused(model):
    rows = window()
    rows[1] = {**window(seed=2)[1]}
    with pytest.raises(P.SharedPagesError, match="do not start with the same pages"):
        merge(model, rows)
    rows = window()
    rows[2]["pixel_values"] = rows[2]["pixel_values"] + 1
    with pytest.raises(P.SharedPagesError, match="different images"):
        merge(model, rows)


def test_a_window_is_the_rows_the_sidecar_counts():
    data = P.WindowDataset([{"n": n} for n in range(6)], [3, 1, 2])
    assert [[row["n"] for row in data[i]] for i in range(len(data))] == [[0, 1, 2], [3], [4, 5]]
    assert all(row[P.IN_WINDOW] for i in range(3) for row in data[i])
    with pytest.raises(P.SharedPagesError, match="describes 5 rows"):
        P.WindowDataset([{}] * 6, [3, 2])


def test_an_attention_mask_is_refused():
    wrapped = P.attending(lambda *a, **k: None)
    with pytest.raises(P.SharedPagesError, match="attention mask"):
        wrapped(None, None, None, None, object(), **{P.ATTENDED: torch.arange(2)})
