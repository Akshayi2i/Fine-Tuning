"""Loading a model version and generating from it — the shared primitive.

Evaluation (IMPL-08), calibration (IMPL-09), serving (IMPL-11) and testing
(IMPL-12) all run the model through here. Building it once, below all four, is
what breaks the dependency cycle they would otherwise form, and what makes
"test == prod" a property of the code rather than a discipline.

Scope is deliberately narrow: **resolve a version, generate, return text and
logprobs.** No confidence calibration, no document-type classification, no
adapter routing — those are higher-level concerns that import this module, never
the other way round.

Backends are swappable (vLLM for serving, HF for local eval, GGUF for the
portable path) behind one interface, so the same calls work everywhere. Logprobs
are mandatory-capable: a backend that cannot return them cannot support the
confidence signal the whole pipeline depends on (arch §5).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from artifact_registry.blob_client import BlobClient
from inference_core.runner_config import Backend, RunnerConfig, load_runner_config
from inference_core.stall_guard import stall_guard
from registry_utils.query_registry import ResolvedModel, resolve_model_version

log = logging.getLogger(__name__)


class ModelRunnerError(RuntimeError):
    """Raised when a model cannot be loaded or generation fails."""


class ModelTransportError(ModelRunnerError):
    """The request never produced an answer from the model: the server could not
    be reached, the connection broke off, or it (or a proxy before it) answered
    with a server-side error. Another try may work; a bad request (a 4xx) is
    the plain :class:`ModelRunnerError` and will fail again.

    Told apart so that a document is never served as read when part of it was
    never sent to the model (``serving.pipeline``): a window lost to the
    transport is not a window the model read badly.
    """

#: HTTP statuses that mean the server side failed, not the request: a request
#: timeout, too many requests, any 5xx (a RunPod proxy answers 502 and 520-524
#: while its pod is down or restarting).
TRANSPORT_STATUSES = frozenset({408, 425, 429}) | frozenset(range(500, 600))


@dataclass
class Generation:
    """One generation, with everything confidence needs."""

    text: str
    tokens: list[str] = field(default_factory=list)
    token_logprobs: list[float] = field(default_factory=list)
    finish_reason: str = "stop"
    generation_fingerprint: str = ""
    latency_ms: float | None = None
    #: The prompt's length in tokens, page images included, when the backend says.
    prompt_tokens: int | None = None
    #: Milliseconds until the first answer token arrived - time queued plus time
    #: reading the prompt - when the backend streams; the rest is writing.
    first_token_ms: float | None = None
    #: Per token, the best logprob of a token other than the one written (the
    #: second-best when the written one was the model's first choice), None
    #: where the backend gave none; empty when it gave none at all. The margin
    #: between the two says how near another value was
    #: (``span_map.FieldSpan.top2_margin``). Requested as ``top_logprobs: 2``.
    token_top2_logprobs: list[float | None] = field(default_factory=list)

    @property
    def has_logprobs(self) -> bool:
        return bool(self.tokens) and len(self.tokens) == len(self.token_logprobs)

    def assert_logprobs(self) -> None:
        """Fail loudly when logprobs are missing.

        Silently returning an extraction with no confidence would hand the caller
        something that looks like a clean result and cannot be risk-routed.
        """
        if not self.has_logprobs:
            raise ModelRunnerError(
                f"generation returned no usable logprobs ({len(self.tokens)} tokens, "
                f"{len(self.token_logprobs)} logprobs). Per-field confidence is derived from "
                "them (arch §5); without them nothing downstream can route low-confidence "
                "fields to review."
            )

    def truncated(self) -> bool:
        """Whether the answer was cut off: at the token limit, stopped by the
        backend because it had started repeating itself (:data:`STOPPED_REPEATING`),
        or ended by a stream that broke off before the server finished it
        (:data:`STREAM_CUT`).

        Worth surfacing: on a long Loss Run, truncation silently drops claim rows
        — a recall failure that per-field confidence cannot see, because the
        missing rows produced no tokens.
        """
        return self.finish_reason in ("length", "max_tokens", STOPPED_REPEATING, STREAM_CUT, DEADLINE_CUT)


#: The finish reason of an answer a backend stopped because its end had become
#: one passage over and over (``inference_core.openai_backend.repeating_tail``).
#: Left to run, such an answer writes to the token limit - minutes for one
#: window - and is then refused as cut off anyway.
STOPPED_REPEATING = "repetition"

#: The finish reason of a streamed answer whose stream ended before the server
#: said it was done - no finish reason, no ``[DONE]``: a proxy or the server
#: closed the connection mid-answer. Its text is the start of an answer, so it
#: counts as cut off, and the window is read again over fewer pages.
STREAM_CUT = "stream_cut"

#: The finish reason of a streamed answer still being written when its request's deadline came
#: (``OpenAIChatBackend(request_deadline=)``): the server was slow, not the answer wrong. Cut off like
#: :data:`STREAM_CUT` - smaller windows write shorter answers - but a one-page window past it never had its
#: answer read, so it is lost, not dropped (``serving.pipeline._settle``; code review 2026-11-10).
DEADLINE_CUT = "deadline"


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

def assert_tokens_reconstruct(text: str, tokens: list[str], where: str) -> None:
    """Assert the token list rebuilds the generated text exactly.

    **This is the invariant the whole confidence signal rests on.**
    :func:`inference_core.span_map.map_field_spans` locates each field by
    character offset and then attributes the tokens covering that range. If the
    tokens do not concatenate back to the same string — one dropped special
    token, one decode that stripped whitespace — every offset after the
    divergence is wrong, and confidence is attributed to the wrong field.

    Nothing downstream can detect that. The numbers stay in range, the schema
    still validates, and a field the model was unsure about reports the
    confidence of its neighbour. So it is checked here, once, at the only place
    that knows both halves.
    """
    rebuilt = "".join(tokens)
    if rebuilt == text:
        return

    # Locate the first divergence: "they differ" is not actionable on a 4,000
    # character generation.
    index = next(
        (i for i, (a, b) in enumerate(zip(rebuilt, text, strict=False)) if a != b),
        min(len(rebuilt), len(text)),
    )
    raise ModelRunnerError(
        f"{where}: the returned tokens do not reconstruct the generated text "
        f"({len(rebuilt)} chars from {len(tokens)} tokens vs {len(text)} chars of text; "
        f"first difference at {index}: {rebuilt[max(0, index - 30):index + 30]!r} vs "
        f"{text[max(0, index - 30):index + 30]!r}). Per-field confidence is attributed by "
        "character offset, so a mismatch here silently gives each field its neighbour's "
        "confidence — with no error anywhere downstream. Decode without skipping special "
        "tokens, and return the per-token strings the decoder actually produced."
    )


def incremental_token_text(processor: Any, generated_ids: Any, text: str) -> list[str]:
    """One string per generated id, in order, so the pieces concatenate back to
    ``text`` even when a character's bytes span two byte-level BPE tokens.

    Decoding a token id on its own yields U+FFFD for a partial UTF-8 byte (a
    non-ASCII name, an em-dash, a bullet): the pieces then do not rebuild the
    text and :func:`assert_tokens_reconstruct` aborts the whole generation. So
    each step decodes the running prefix instead, holds back a trailing
    unfinished character, and attributes it to the step that completes it -
    nothing to the step that began it (an empty string, like a special token).
    """
    pieces: list[str] = []
    previous = ""
    for index in range(1, len(generated_ids) + 1):
        decoded = processor.decode(generated_ids[:index], skip_special_tokens=True)
        stable = decoded.rstrip("�")           # trailing bytes of a character not yet whole
        piece = stable[len(previous):] if stable.startswith(previous) else ""
        pieces.append(piece)
        previous += piece
    # A generation cut off mid-character keeps its replacement char(s) in text;
    # give that tail to the last piece so the pieces still rebuild text exactly.
    if previous != text and text.startswith(previous):
        tail = text[len(previous):]
        if pieces:
            pieces[-1] += tail
        else:
            pieces.append(tail)
    return pieces


class ModelBackend(ABC):
    """What every backend must provide."""

    @abstractmethod
    def generate(self, messages: list[dict[str, Any]], config: RunnerConfig,
                 adapter: str | None = None) -> Generation: ...

    @abstractmethod
    def supports_logprobs(self) -> bool: ...

    def close(self) -> None:
        """Release whatever the backend holds (GPU memory). Default: nothing."""
        return None

    def supports_submit(self) -> bool:
        """Whether :meth:`submit` sends one request on its own, to be answered
        while others run. A backend that can only run a batch to its end (the
        in-process engine) cannot: a caller then waits for the whole batch."""
        return False

    def submit(self, messages: list[dict[str, Any]], config: RunnerConfig,
               adapter: str | None = None) -> Future:
        """One request, sent now: a future of its :class:`Generation`, or of the
        exception that failed it (returned, never raised)."""
        raise NotImplementedError(f"{type(self).__name__} runs batches only")

    def generate_batch(
        self,
        messages_list: list[list[dict[str, Any]]],
        configs: list[RunnerConfig],
        adapter: str | None = None,
    ) -> list[Generation | Exception]:
        """Several independent requests. One result per request, in order.

        A failure is returned in its slot rather than raised, so one bad request
        does not lose the others. The default runs them one at a time; a backend
        that can batch (vLLM) overrides it and runs them together.
        """
        import time

        out: list[Generation | Exception] = []
        for messages, config in zip(messages_list, configs, strict=True):
            started = time.perf_counter()
            try:
                result = self.generate(messages, config, adapter=adapter)
            except Exception as exc:  # noqa: BLE001 - reported per request, not raised
                out.append(exc)
                continue
            if result.latency_ms is None:
                # One at a time, so each request's own time is how long it took.
                result.latency_ms = round((time.perf_counter() - started) * 1000, 1)
            out.append(result)
        return out


class EchoBackend(ModelBackend):
    """Deterministic stub for tests — no GPU, no weights, no network.

    Returns a canned response with synthetic tokens that reconstruct the text
    exactly, so :mod:`inference_core.span_map` can be exercised end to end.
    """

    def __init__(self, response: str = '{"line_of_business":[]}', chunk: int = 4) -> None:
        self.response = response
        self.chunk = chunk
        self.calls: list[dict[str, Any]] = []

    def supports_logprobs(self) -> bool:
        return True

    def generate(self, messages, config, adapter=None) -> Generation:
        self.calls.append({"messages": messages, "adapter": adapter,
                           "temperature": config.temperature,
                           "json_schema": config.json_schema})
        tokens = [self.response[i:i + self.chunk] for i in range(0, len(self.response), self.chunk)]
        return Generation(
            text=self.response,
            tokens=tokens,
            token_logprobs=[-0.01 * (i % 5) for i in range(len(tokens))],
            generation_fingerprint=config.fingerprint(),
        )


#: Structured decoding without free whitespace. With it allowed, the grammar
#: accepts any run of spaces and newlines between tokens, and a model that
#: drifts there writes newlines until max_new_tokens - one validation answer
#: ran 30,000 lines. xgrammar without it writes json.dumps' own separators
#: (", " and ": "), which is how the training answers are written. Only the
#: xgrammar and guidance backends take the setting, so xgrammar is named; every
#: scope's schema is inside what it supports (tests/test_vllm_patches.py).
STRUCTURED_OUTPUTS_ENGINE = {"backend": "xgrammar", "disable_any_whitespace": True}

#: The sampling settings left at their neutral values on every request, in
#: process and to a served model alike (``openai_backend.OpenAIChatBackend.payload``).
#: A stock ``vllm serve`` fills what a request leaves out from the model's own
#: generation config (``--generation-config auto``, its default): Qwen3-VL's
#: ships a top_k and could ship a repetition penalty, and a repetition penalty
#: changes greedy decoding - a schedule's repeated "$500" made less likely each
#: time. Sent explicitly, so no server setting moves them; start the server with
#: ``--generation-config vllm`` as well (configs/inference/vllm_serving.yaml).
PINNED_SAMPLING: dict[str, Any] = {
    "repetition_penalty": 1.0,
    "top_k": -1,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
}


def structured_outputs_params() -> tuple[str, Any]:
    """``(SamplingParams keyword, class)`` for a request's JSON schema:
    ``structured_outputs=StructuredOutputsParams`` (vLLM 0.11), else the
    deprecated ``guided_decoding=GuidedDecodingParams``.

    Neither importable is a :class:`ModelRunnerError`, never a warning: an
    evaluation that asked for a schema and decoded without one measured an
    unconstrained model as the constrained one serving runs.
    """
    try:
        from vllm.sampling_params import StructuredOutputsParams
    except ImportError:
        pass
    else:
        return "structured_outputs", StructuredOutputsParams
    try:
        from vllm.sampling_params import GuidedDecodingParams
    except ImportError as exc:
        raise ModelRunnerError(
            "structured outputs are configured (a JSON schema per request), but this vLLM exposes "
            "neither StructuredOutputsParams nor GuidedDecodingParams: generating without the schema "
            "would measure an unconstrained model as the constrained one serving runs (arch v2.1 "
            "§13). Install the pinned vLLM (0.11)."
        ) from exc
    return "guided_decoding", GuidedDecodingParams


def second_best(alternatives: Any, chosen: Any) -> float | None:
    """The best logprob among ``alternatives`` (key -> logprob) other than
    ``chosen``'s; None when there is no other."""
    others = [float(logprob) for key, logprob in alternatives if key != chosen]
    return max(others) if others else None


def to_vllm_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chat messages with ms-swift image parts rewritten for ``LLM.chat``.

    Corpus rows and serving requests carry ``{"type": "image", "image": x}`` -
    ms-swift's shape, which training reads. vLLM's chat parser knows no ``image``
    part and refused every row ("Unknown part type: image"), so checkpoint
    selection scored nothing. A path or bytes becomes an opened ``image_pil``
    (no local-media allow-list needed); a URL becomes ``image_url``.
    """
    import io

    def part(block: Any) -> Any:
        if not (isinstance(block, dict) and block.get("type") == "image"):
            return block
        image = block.get("image")
        if isinstance(image, str) and image.startswith(("http://", "https://", "data:")):
            return {"type": "image_url", "image_url": {"url": image}}
        from PIL import Image

        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                opened.load()
                return {"type": "image_pil", "image_pil": opened.copy()}
        if isinstance(image, bytes):
            with Image.open(io.BytesIO(image)) as opened:
                opened.load()
                return {"type": "image_pil", "image_pil": opened.copy()}
        if isinstance(image, Image.Image):
            return {"type": "image_pil", "image_pil": image}
        raise ModelRunnerError(f"image part holds {type(image).__name__}, not a path, bytes or image")

    return [
        {**message, "content": [part(b) for b in message["content"]]}
        if isinstance(message.get("content"), list) else message
        for message in messages
    ]


#: One page-reading thread pool for the process, created on first use and reused
#: by every ``generate_batch`` call, so a hot serving path (a batch per policy
#: call) does not build and tear down a pool each time. ``ThreadPoolExecutor``
#: registers an ``atexit`` join, so the idle workers do not block interpreter exit.
_PAGE_POOL: Any = None
_PAGE_POOL_LOCK = threading.Lock()
#: How many requests' pages are decoded at once. Page decode (PIL) releases the
#: GIL, so threads overlap; capped so a large batch does not oversubscribe cores.
PAGE_PREP_WORKERS = 8


def _page_pool() -> Any:
    global _PAGE_POOL
    if _PAGE_POOL is None:
        with _PAGE_POOL_LOCK:
            if _PAGE_POOL is None:
                from concurrent.futures import ThreadPoolExecutor

                _PAGE_POOL = ThreadPoolExecutor(max_workers=PAGE_PREP_WORKERS,
                                                thread_name_prefix="pageprep")
    return _PAGE_POOL


def read_pages_concurrently(messages_list: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    """``to_vllm_messages`` for a whole batch, built in parallel and returned in
    the same order. Reading a request's pages opens and decodes its images
    (``to_vllm_messages`` -> PIL), which releases the GIL, so a batch's requests
    are prepared on a shared thread pool (:func:`_page_pool`) instead of one after
    another (the "reading pages" time the call logs). A batch of one is built
    inline; the result is identical either way, so no output changes."""
    if len(messages_list) <= 1:
        return [to_vllm_messages(m) for m in messages_list]
    return list(_page_pool().map(to_vllm_messages, messages_list))


def repeatable_engine_settings(config: RunnerConfig) -> dict[str, Any]:
    """The engine arguments, and the environment, for ``config.repeatable``.

    Batch-invariant kernels (``VLLM_BATCH_INVARIANT``) make a request's numbers
    independent of what shares its batch, where the installed vLLM has them; the
    prefix cache is turned off either way, so no request reuses another's
    computed prompt. Set before vLLM is imported: it reads the variable then.
    """
    if not config.repeatable:
        return {}
    import importlib.util
    import os

    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    try:
        has_kernels = importlib.util.find_spec("vllm.model_executor.layers.batch_invariant") is not None
    except ModuleNotFoundError:
        has_kernels = False
    if not has_kernels:
        log.warning(
            "repeatable generation asked for, and this vLLM has no batch-invariant kernels: "
            "only the prefix cache is turned off, so answers may still differ between runs"
        )
    return {"enable_prefix_caching": False}


class _WrittenSoFar:
    """One request's answer gathered from vLLM's step-by-step (``DELTA``) outputs: what ``LLM.chat`` returns whole
    at the end, readable while it is written."""

    def __init__(self) -> None:
        self.pieces: list[str] = []
        self.token_ids: list[int] = []
        self.logprobs: list[Any] = []
        self.length = self.checked_at = 0
        self.finish_reason: str | None = None
        self.prompt_token_ids: list[int] | None = None
        self.finished = False

    def take(self, output: Any) -> None:
        if getattr(output, "prompt_token_ids", None) is not None:
            self.prompt_token_ids = output.prompt_token_ids
        for completion in (getattr(output, "outputs", None) or [])[:1]:
            piece = completion.text or ""
            ids = list(completion.token_ids or [])
            self.pieces.append(piece)
            self.length += len(piece)
            self.token_ids += ids
            # vLLM 0.11.0 slices a step's logprobs to its new tokens - and hands the whole list back for a step that
            # wrote none (``logprobs[-0:]``, output_processor._new_completion_output), so those add nothing.
            if ids and completion.logprobs:
                self.logprobs += list(completion.logprobs)[-len(ids):]
            if completion.finish_reason is not None:
                self.finish_reason = completion.finish_reason
        if getattr(output, "finished", False):
            self.finished = True

    @property
    def text(self) -> str:
        return "".join(self.pieces)

    def stopped(self) -> None:
        self.finish_reason, self.finished = STOPPED_REPEATING, True

    def as_output(self) -> Any:
        """In the shape ``_to_generation`` reads from ``LLM.chat``'s ``RequestOutput``."""
        from types import SimpleNamespace

        completion = SimpleNamespace(text=self.text, token_ids=self.token_ids, logprobs=self.logprobs or None,
                                     finish_reason=self.finish_reason)
        return SimpleNamespace(outputs=[completion], prompt_token_ids=self.prompt_token_ids)


def watched_chat(engine: Any, requests: list[Any], params: list[Any], lora_request: Any) -> list[Any]:
    """``LLM.chat(requests, params, lora_request=...)``, with each answer watched as it is written and stopped once it
    repeats itself, by the tests the served model's stream is stopped by (``openai_backend.repetition``).

    Why: ``LLM.chat`` returns only finished answers (it sets every request to ``FINAL_ONLY``), so a loop ran to the
    token limit - about 246 s of one call for an answer nobody keeps (2026-11-09: 5 of 252 readings), while
    production stops the same answer at 6,000-14,000 characters (``scripts/loop_guard_check``, 2026-11-11). Selection
    then judged checkpoints on answers ended otherwise than production ends them.

    Done as ``LLM.chat`` does it in vLLM 0.11.0 (``vllm/entrypoints/llm.py``): ``preprocess_chat``, each request
    added to the engine in order, ``step`` until none is left - with each request's output asked for step by step
    (``DELTA``), its pieces gathered (:class:`_WrittenSoFar`), and ``abort_request`` for a loop, after which vLLM
    drops it and ignores what is still on its way (``output_processor.process_outputs``). Left out of ``chat``'s
    path: the default per-modality adapters, which this engine does not set, and the prompt truncation it does not
    ask for. Each answer is checked every :data:`~inference_core.openai_backend.REPEAT_CHECK_CHARS` characters, as
    the stream is. Returns the outputs in the order of ``requests``.
    """
    from vllm.sampling_params import RequestOutputKind

    from inference_core.openai_backend import REPEAT_CHECK_CHARS, repetition

    prompts = engine.preprocess_chat(messages=requests)
    llm = engine.llm_engine
    order: list[str] = []
    for prompt, param in zip(prompts, params, strict=True):
        param.output_kind = RequestOutputKind.DELTA
        request_id = str(next(engine.request_counter))
        llm.add_request(request_id, prompt, param, lora_request=lora_request, tokenization_kwargs={})
        order.append(request_id)
    answers = {request_id: _WrittenSoFar() for request_id in order}
    while llm.has_unfinished_requests():
        for output in llm.step():
            answer = answers.get(output.request_id)
            if answer is None or answer.finished:
                continue
            answer.take(output)
            if answer.finished or answer.length - answer.checked_at < REPEAT_CHECK_CHARS:
                continue
            answer.checked_at = answer.length
            if (found := repetition(answer.text)) is not None:
                llm.abort_request([output.request_id])
                answer.stopped()
                log.warning("an answer %s after %d characters; stopped", found[1], answer.length)
    return [answers[request_id].as_output() for request_id in order]


#: How long :meth:`VLLMBackend.close` waits for the engine's own process to be gone.
ENGINE_EXIT_WAIT_S = 30.0


def _wait_for_engine_processes(core: Any, seconds: float = ENGINE_EXIT_WAIT_S) -> None:
    """Wait until the engine core's processes have ended, so their GPU memory is handed back before the card's
    turn is let go. vLLM 0.11.0's shutdown waits 5 s for them, then sends SIGKILL and returns without waiting
    (``vllm.v1.utils.shutdown``): a process still dying then would free its memory after the turn. Best effort:
    an engine without those processes (one process, a stand-in) waits for nothing."""
    manager = getattr(getattr(core, "resources", None), "engine_manager", None)
    deadline = time.monotonic() + seconds
    for proc in list(getattr(manager, "processes", None) or []):
        try:
            if proc.is_alive():
                proc.join(max(0.0, deadline - time.monotonic()))
            if proc.is_alive():
                log.warning("the vLLM engine core process %s had not ended %.0f s after its shutdown",
                            getattr(proc, "pid", "?"), seconds)
        except Exception:  # noqa: BLE001 - waiting is a courtesy to the card's other engines, never a failure
            log.debug("could not wait for a vLLM engine core process", exc_info=True)


class VLLMBackend(ModelBackend):
    """vLLM — the serving path. Multi-LoRA hot-swap, OpenAI-compatible."""

    def __init__(self, resolved: ResolvedModel, config: RunnerConfig) -> None:
        self.resolved = resolved
        self.config = config
        self._engine = None
        self._own_process = False

    def supports_logprobs(self) -> bool:
        return True

    def close(self) -> None:
        """Drop the engine and hand its GPU memory back.

        One pipeline process loads several engines in turn — the base for
        checkpoint selection, the merged bf16 for calibration and the golden
        eval, then each quantized format. An engine takes
        ``gpu_memory_utilization`` of the card and nothing freed it, so the
        second load failed for want of memory it could see was allocated.

        In the card's turn (``engine_slots.card_turn``), as a start is: with several engines on
        one card, memory handed back while another engine starts fails that start (the smoke
        gate, 2026-12-19). One engine a card: no turn, as before.
        """
        if self._engine is None:
            return
        from inference_core import engine_slots

        with engine_slots.card_turn(doing="stopping"):
            self._release()

    def _release(self) -> None:
        """:meth:`close`'s work: the engine dropped and its memory handed back."""
        engine, self._engine = self._engine, None
        if getattr(self, "_own_process", False):
            # vLLM 0.11.0's LLMEngine has no shutdown of its own; its engine-core client ends the child process,
            # which holds the GPU memory. Only then: the one-process path is left as it was proven.
            core = getattr(getattr(engine, "llm_engine", None), "engine_core", None)
            shutdown = getattr(core, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:  # noqa: BLE001 - best effort; the GC below still runs
                    log.warning("the vLLM engine core did not shut down cleanly", exc_info=True)
                _wait_for_engine_processes(core)
        del engine
        import gc

        try:  # pragma: no cover - needs vLLM and a GPU
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:  # noqa: BLE001 - best effort; the GC below still runs
            pass
        gc.collect()
        try:  # pragma: no cover - needs torch with CUDA
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _load(self, config: RunnerConfig):
        """Build the engine once and keep it. A cold start per request would
        reload 16GB of weights for every document."""
        if self._engine is not None:
            return self._engine

        import os

        from inference_core.vllm_patches import patch_for_engine_process, patch_qwen3_vl_lora

        # vLLM's usage report off: by default its engine sends hardware and model settings to vLLM's servers from a
        # thread of its own (seen on the pod 2026-11-11, where it failed reading the CPU). This pipeline reads
        # customers' policies; nothing of it goes out but what the pipeline sends. Inherited by the engine core.
        os.environ["VLLM_NO_USAGE_STATS"] = "1"
        os.environ["DO_NOT_TRACK"] = "1"
        # Before vLLM is imported (inference_core.vllm_patches): the engine core in its own process, so requests
        # are prepared while it generates, or in this one.
        self._own_process = bool(getattr(config, "engine_in_own_process", False))
        if self._own_process:
            patch_for_engine_process()
        else:
            patch_qwen3_vl_lora()
        repeatable = repeatable_engine_settings(config)
        from vllm import LLM

        from common.gpu import require_cuda

        require_cuda("the vLLM engine")

        # Checked where the engine is built, which is the only place the mode can
        # still be changed. The comment below used to claim this and nothing did.
        config.assert_logprobs_are_the_models_own()
        if config.structured_outputs:
            structured_outputs_params()           # refused here, not on the first request
        model_path = self.resolved.get("merged_model") or self.resolved.get("base_model")
        if not model_path:
            raise ModelRunnerError(
                f"{self.resolved.get('tag')} resolves to no servable weights "
                f"({dict(self.resolved)}). vLLM serves a merged model or the base; a bare adapter "
                "stack has to be merged first (IMPL-10)."
            )

        from common.config import pixel_budget

        # The pixel budget training resized pages to (common.config.pixel_budget),
        # passed to the processor explicitly. Left to its default the engine
        # resized to a budget nobody chose — identical today by coincidence, and
        # silently different the day either side's budget moved.
        min_pixels, max_pixels = pixel_budget()
        engine_extras = dict(repeatable)
        if config.mm_processor_cache_gb is not None:
            engine_extras["mm_processor_cache_gb"] = config.mm_processor_cache_gb
        from inference_core import engine_slots

        # Several engines on one card (time change 11, ``evaluation.engines_per_gpu``): each takes its share of
        # the card, and starts while no other engine on it does, since vLLM sizes its cache from the memory it
        # finds free. One engine a card: no share, no turn, as before.
        with engine_slots.card_turn():
            self._engine = LLM(
                model=model_path,
                mm_processor_kwargs={"min_pixels": min_pixels, "max_pixels": max_pixels},
                enable_lora=config.enable_lora,
                max_loras=config.max_loras,
                max_lora_rank=config.max_lora_rank,
                max_model_len=config.max_seq_len,
                gpu_memory_utilization=engine_slots.utilization(config.gpu_memory_utilization),
                seed=config.seed,
                # Engine-level, not per request: without it the confidence features
                # read the post-mask distribution under structured decoding (§5.1).
                logprobs_mode=config.logprobs_mode,
                structured_outputs_config=STRUCTURED_OUTPUTS_ENGINE,
                **engine_extras,
            )
        log.info("vLLM engine up on %s (lora=%s, repeatable=%s)", model_path, config.enable_lora,
                 config.repeatable)
        return self._engine

    @staticmethod
    def _imports():
        try:
            from vllm import SamplingParams
            from vllm.lora.request import LoRARequest
        except ImportError as exc:  # pragma: no cover - optional heavy dep
            raise ModelRunnerError(
                'vLLM is not installed. Install the [serve] extra on the pod: pip install -e ".[serve]"'
            ) from exc
        return SamplingParams, LoRARequest

    @staticmethod
    def _sampling_params(config: RunnerConfig):
        SamplingParams, _ = VLLMBackend._imports()
        sampling: dict[str, Any] = {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_new_tokens,
            # Requested per token, not per sequence: confidence is per field, and
            # a sequence-level score cannot be attributed to one. Two: the second
            # best gives each value its near-tie margin.
            "logprobs": config.top_logprobs if config.logprobs else None,
            "seed": config.seed,
            # Pinned as the served model's requests pin them
            # (``openai_backend.PINNED_SAMPLING``): the model's own generation
            # config must not decide them on one path and not the other.
            **PINNED_SAMPLING,
        }

        # Structured decoding against the target schema (arch v2.1 §13).
        # Guarantees structural validity and stops an enum field taking an
        # invalid value — the model cannot emit a doc type or LoB outside the
        # enum, because those tokens are masked at decode time.
        #
        # THE CAVEAT THAT MATTERS: masking changes the distribution the sampler
        # sees, so `logprobs_mode: raw_logprobs` must be set on the engine or
        # every confidence feature is computed on the post-mask distribution
        # rather than the model's own (§5.1). That is an engine-level setting,
        # asserted at load, not a per-request one — a calibrator fitted on masked
        # logprobs describes a distribution the model never produced.
        if getattr(config, "json_schema", None):
            key, params = structured_outputs_params()
            sampling[key] = params(json=config.json_schema)
        return SamplingParams(**{k: v for k, v in sampling.items() if v is not None})

    @staticmethod
    def _lora(adapter: str | None):
        _, LoRARequest = VLLMBackend._imports()
        # Hot-swap rather than reload. The adapter is a per-request argument
        # precisely so one engine serves every document type (arch §4).
        return LoRARequest(adapter, abs(hash(adapter)) % (10 ** 8), adapter) if adapter else None

    @staticmethod
    def _to_generation(output: Any, config: RunnerConfig, latency_ms: float) -> Generation:
        if not output or not output.outputs:
            raise ModelRunnerError("vLLM returned no completion for this request")
        completion = output.outputs[0]

        tokens, logprobs = [], []
        seconds: list[float | None] = []
        token_ids = list(getattr(completion, "token_ids", None) or [])
        for index, step in enumerate(completion.logprobs or []):
            # Each step maps token_id -> Logprob. The sampled token is looked up
            # by its id, not as the rank-1 entry: under raw_logprobs with
            # structured decoding the sampled token is the best VALID one, which
            # need not be rank 1 in the unmasked distribution — picking rank 1
            # recorded a token that was never emitted and broke reconstruction.
            chosen_id = token_ids[index] if index < len(token_ids) else None
            chosen = step.get(chosen_id) if chosen_id is not None else None
            if chosen is None:
                chosen_id, chosen = next(((tid, lp) for tid, lp in step.items() if getattr(lp, "rank", 1) == 1),
                                         (None, None))
            if chosen is None:
                continue
            tokens.append(chosen.decoded_token)
            logprobs.append(float(chosen.logprob))
            # The step holds the top `logprobs` tokens and the sampled one.
            seconds.append(second_best(((tid, lp.logprob) for tid, lp in step.items()), chosen_id))

        text = completion.text
        if tokens and "".join(tokens) != text and "".join(tokens[:-1]) == text:
            # The end-of-turn token (<|im_end|>) that stopped generation: vLLM
            # returns it among the tokens and logprobs but not in the text. It
            # carries no field, so it is dropped - only it, and only when the rest
            # reconstructs the text exactly. Left in, every completed answer
            # failed the check below and was scored as empty.
            tokens, logprobs, seconds = tokens[:-1], logprobs[:-1], seconds[:-1]
        if tokens and completion.finish_reason == STOPPED_REPEATING:
            # Stopped part-way (watched_chat): the detokenizer may still hold back the last characters it has, so
            # the text is what the tokens written spell. The answer is cut off and read again in halves either way.
            text = "".join(tokens)
        if tokens:
            assert_tokens_reconstruct(text, tokens, "vLLM")

        prompt_ids = getattr(output, "prompt_token_ids", None)
        return Generation(
            text=text,
            tokens=tokens,
            token_logprobs=logprobs,
            finish_reason=completion.finish_reason or "stop",
            generation_fingerprint=config.fingerprint(),
            latency_ms=round(latency_ms, 1),
            prompt_tokens=len(prompt_ids) if prompt_ids is not None else None,
            token_top2_logprobs=seconds if any(value is not None for value in seconds) else [],
        )

    def generate(self, messages, config, adapter=None) -> Generation:
        import time

        engine = self._load(config)
        params = self._sampling_params(config)
        started = time.perf_counter()
        with stall_guard(getattr(config, "call_timeout_seconds", None), "a vLLM generation call"):
            outputs = watched_chat(engine, [to_vllm_messages(messages)], [params], self._lora(adapter))
        latency_ms = (time.perf_counter() - started) * 1000
        return self._to_generation(outputs[0] if outputs else None, config, latency_ms)

    def generate_batch(self, messages_list, configs, adapter=None):
        """All requests in ONE call of the engine (:func:`watched_chat`, ``LLM.chat`` with each answer watched).

        vLLM schedules them together (continuous batching), so a policy's windows
        run concurrently rather than one after another. Each request keeps its
        own sampling parameters — every window is constrained to a different
        schema slice. The shared wall time is reported on each result, because
        that is how long each one actually waited.
        """
        import time

        if not messages_list:
            return []
        engine = self._load(configs[0])
        params = [self._sampling_params(config) for config in configs]
        started = time.perf_counter()
        try:
            with stall_guard(getattr(configs[0], "call_timeout_seconds", None),
                             f"a vLLM call of {len(messages_list)} request(s)"):
                requests = read_pages_concurrently(messages_list)
                decoded = time.perf_counter()
                outputs = watched_chat(engine, requests, params, self._lora(adapter))
        except Exception as exc:  # noqa: BLE001 - the whole batch failed; say so per slot
            return [exc for _ in messages_list]
        finished = time.perf_counter()
        latency_ms = (finished - started) * 1000
        # Where a call's time goes, for the speed work: reading the pages here, then the engine (its own request
        # preparation and generation together, which it does not report apart).
        log.info("vLLM call of %d request(s): %.1f s reading pages, %.1f s in the engine",
                 len(messages_list), decoded - started, finished - decoded)

        results: list[Generation | Exception] = []
        for index, config in enumerate(configs):
            try:
                output = outputs[index] if index < len(outputs) else None
                results.append(self._to_generation(output, config, latency_ms))
            except Exception as exc:  # noqa: BLE001 - reported per request
                results.append(exc)
        return results


class HFBackend(ModelBackend):
    """Transformers — local evaluation, and the fallback when vLLM cannot serve."""

    def __init__(self, resolved: ResolvedModel, config: RunnerConfig) -> None:
        self.resolved = resolved
        self.config = config
        self._model = None
        self._processor = None

    def supports_logprobs(self) -> bool:
        return True   # generate(output_scores=True, return_dict_in_generate=True)

    def _load(self, config: RunnerConfig):
        """Load model and processor once, applying the adapter stack if present."""
        if self._model is not None:
            return self._model, self._processor

        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        from common.gpu import require_cuda

        require_cuda("the Hugging Face backend")
        base = self.resolved.get("merged_model") or self.resolved.get("base_model")
        if not base:
            raise ModelRunnerError(
                f"{self.resolved.get('tag')} resolves to no weights ({dict(self.resolved)})"
            )

        model = AutoModelForVision2Seq.from_pretrained(
            # "cuda", not "auto": auto quietly offloads layers to the CPU when
            # VRAM runs short, and every generation then crawls.
            base, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True,
        )

        # Foundation first, then the per-type LoRA on top — the order they were
        # trained in. Reversing it produces a different model from the one that
        # was evaluated (arch §4).
        for adapter_path in (self.resolved.get("foundation_adapter"),
                             self.resolved.get("type_adapter")):
            if not adapter_path:
                continue
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
            log.info("applied adapter %s", adapter_path)

        model.eval()
        self._model = model
        self._processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
        return self._model, self._processor

    def loaded_adapters(self) -> list[str]:
        """The adapters bound at load time: the only ones a request may name."""
        return [str(path) for path in (self.resolved.get("foundation_adapter"),
                                       self.resolved.get("type_adapter")) if path]

    def generate(self, messages, config, adapter=None) -> Generation:
        import contextlib
        import time

        # Checked before the dependency import: asking this backend to hot-swap
        # an adapter is a contract violation whether or not torch is installed,
        # and reporting it as a missing dependency sends the reader to the wrong
        # problem entirely.
        if adapter and adapter not in self.loaded_adapters():
            # HF applies adapters at load time, not per request. Silently ignoring
            # a mismatch would serve one document type's weights under another's
            # routing decision.
            raise ModelRunnerError(
                f"this backend was loaded with adapter(s) {self.loaded_adapters()} and "
                f"was asked to generate with {adapter!r}. Transformers binds adapters at load "
                "time; per-request hot-swap is the vLLM path (IMPL-11). Load a runner per adapter, "
                "or serve through vLLM."
            )

        try:
            import torch
        except ImportError as exc:  # pragma: no cover - optional heavy dep
            raise ModelRunnerError(
                'transformers/torch are not installed. Install the [train] extra: pip install -e ".[train]"'
            ) from exc

        model, processor = self._load(config)
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        prompt_len = inputs["input_ids"].shape[-1]

        # No adapter on the base + adapter model is the base alone (NO_ADAPTER: the
        # line classifier's read): the adapter bound at load is switched off for it.
        base_only = (adapter is None and self.resolved.get("kind") == "base_plus_adapter"
                     and hasattr(model, "disable_adapter"))
        started = time.perf_counter()
        with torch.no_grad(), (model.disable_adapter() if base_only else contextlib.nullcontext()):
            out = model.generate(
                **inputs,
                max_new_tokens=config.max_new_tokens,
                do_sample=not config.is_greedy,
                temperature=config.temperature if not config.is_greedy else None,
                top_p=config.top_p if not config.is_greedy else None,
                output_scores=config.logprobs,
                return_dict_in_generate=True,
            )
        latency_ms = (time.perf_counter() - started) * 1000

        generated_ids = out.sequences[0][prompt_len:]
        text = processor.decode(generated_ids, skip_special_tokens=True)

        tokens: list[str] = []
        logprobs: list[float] = []
        seconds: list[float | None] = []
        if config.logprobs and getattr(out, "scores", None):
            # Per-step text from the running decode, not each id on its own: a
            # byte-level BPE token that is half of a non-ASCII character decodes
            # alone to U+FFFD and would fail reconstruction. The piece is empty
            # for a special token or the first half of such a character.
            pieces = incremental_token_text(processor, generated_ids, text)
            for step, token_id, token in zip(out.scores, generated_ids, pieces, strict=False):
                if not token:
                    continue      # a special token or a partial character contributes no text yet
                tokens.append(token)
                distribution = torch.log_softmax(step[0].float(), dim=-1)
                logprobs.append(float(distribution[token_id]))
                values, ids = torch.topk(distribution, 2)
                seconds.append(second_best(zip(ids.tolist(), values.tolist(), strict=True), int(token_id)))

        if tokens:
            assert_tokens_reconstruct(text, tokens, "Transformers")

        finished = generated_ids.shape[-1] >= config.max_new_tokens
        return Generation(
            text=text,
            tokens=tokens,
            token_logprobs=logprobs,
            finish_reason="length" if finished else "stop",
            generation_fingerprint=config.fingerprint(),
            latency_ms=round(latency_ms, 1),
            token_top2_logprobs=seconds,
        )


class GGUFBackend(ModelBackend):
    """llama.cpp — the portable/edge path.

    Qwen3-VL is multimodal, so a GGUF export needs the ``mmproj`` projector file
    alongside the quantized LLM. Whether llama.cpp supports it for this model is
    unverified (arch §13a), which is why GGUF is not the primary serving route.
    """

    def __init__(self, resolved: ResolvedModel, config: RunnerConfig) -> None:
        self.resolved = resolved
        self.config = config

    def supports_logprobs(self) -> bool:
        return True

    def generate(self, messages, config, adapter=None) -> Generation:
        raise NotImplementedError(
            "GGUF serving is the portable path, not the first-cycle one. Confirm llama.cpp "
            "supports Qwen3-VL with an mmproj file before wiring it (arch §13a)."
        )


#: Constructors, not classes: every real backend takes ``(resolved, config)``
#: while the ABC itself takes nothing, so the callable type is the accurate one.
_BACKENDS: dict[Backend, Callable[[ResolvedModel, RunnerConfig], ModelBackend]] = {
    "vllm": VLLMBackend,
    "hf": HFBackend,
    "gguf": GGUFBackend,
}


# --------------------------------------------------------------------------
# Loading and generating
# --------------------------------------------------------------------------

@dataclass
class LoadedModel:
    """A resolved model version plus the backend that runs it."""

    tag: str
    resolved: ResolvedModel
    backend: ModelBackend
    config: RunnerConfig
    #: A LoRA adapter applied to every request that names none of its own: the
    #: base model plus a trained adapter, NOT merged into it (``extract
    #: --adapter``). A request's own adapter (a per-type LoRA) still wins.
    default_adapter: str | None = None

    @property
    def is_base(self) -> bool:
        """Whether this is the untuned base with no adapter.

        The shared path for the pilot's zero-shot baseline (IMPL-15), day-zero
        pre-annotation (IMPL-04), and ``extract --model base`` (IMPL-13).
        """
        return self.resolved.get("kind") == "base"


def release_model(model: Any) -> None:
    """Free a loaded model's backend. A no-op for anything without one."""
    backend = getattr(model, "backend", None)
    if backend is not None and hasattr(backend, "close"):
        backend.close()


def load_model(
    tag: str,
    client: BlobClient,
    *,
    doc_type: str | None = None,
    backend: Backend | None = None,
    quant_format: str | None = None,
    config: RunnerConfig | None = None,
    backend_impl: ModelBackend | None = None,
    adapter: str | None = None,
    label: str | None = None,
) -> LoadedModel:
    """Resolve a version tag and prepare it for generation.

    ``tag`` accepts ``base`` as a first-class value — the untuned model with no
    adapter — as well as ``v1``, ``v2``, and so on.

    Args:
        backend_impl: inject a backend directly, for tests. Production callers
            leave this unset and get the configured backend.
        adapter: a LoRA adapter directory (a training checkpoint, or the run's
            adapter folder) - local, or a Blob prefix copied down once - applied
            to the BASE model on every request, without merging. Only with
            ``tag="base"``. The engine then loads the base weights with LoRA on.
        label: the version name results are filed under; defaults to the base
            plus the adapter's folder names.
    """
    config = config or load_runner_config(backend)
    if adapter is not None and tag != "base":
        raise ModelRunnerError(
            f"--adapter applies a LoRA to the BASE model, but --model is {tag!r}. Use --model base "
            "with --adapter for base + adapter, or --model vN alone for that version (the base with its adapter)."
        )
    resolved = resolve_model_version(tag, client, doc_type=doc_type, quant_format=quant_format)
    default_adapter = None
    if adapter is None and resolved.get("kind") == "base_plus_adapter" and resolved.get("foundation_adapter"):
        # A version of the policy adapter is served as a LoRA on the base, never
        # merged (decision 2026-10-23): the base with its adapter on every request.
        default_adapter = prepare_adapter(str(resolved["foundation_adapter"]), client, config)
    if adapter is not None:
        default_adapter = prepare_adapter(adapter, client, config)
        tag = label or adapter_label(default_adapter)
    if default_adapter is not None:
        # The local copy, not the Blob prefix: vLLM is handed it per request, and
        # the HF backend binds it at load time (HFBackend._load).
        resolved = type(resolved)(resolved)
        resolved["kind"] = "base_plus_adapter"
        resolved["foundation_adapter"] = default_adapter

    if backend_impl is not None:
        impl = backend_impl
    else:
        backend_cls = _BACKENDS.get(config.backend)
        if backend_cls is None:
            raise ModelRunnerError(
                f"unknown backend {config.backend!r}; expected one of {sorted(_BACKENDS)}"
            )
        impl = backend_cls(resolved, config)

    if config.logprobs and not impl.supports_logprobs():
        raise ModelRunnerError(
            f"backend {config.backend!r} cannot return logprobs, but per-field confidence "
            "depends on them (arch §5). Use a backend that can, or accept that this run "
            "produces no confidence signal — and say so explicitly rather than by omission."
        )

    log.info(
        "loaded %s (kind=%s, backend=%s, staged=%s%s)",
        tag, resolved.get("kind"), config.backend, resolved.get("from_staging"),
        f", adapter {default_adapter} applied to every request, not merged" if default_adapter else "",
    )
    return LoadedModel(tag=tag, resolved=resolved, backend=impl, config=config,
                       default_adapter=default_adapter)


def without_adapter(model: LoadedModel) -> LoadedModel:
    """The same engine answering with no adapter: the base model.

    For comparing base and base + adapter on the same documents with one model
    load. The engine was built with LoRA on, and a request with no LoRA request
    runs the base weights alone.
    """
    import dataclasses

    resolved = type(model.resolved)(model.resolved)
    resolved["kind"] = "base"
    resolved["foundation_adapter"] = None
    return dataclasses.replace(model, tag="base", resolved=resolved, default_adapter=None)


#: Where an adapter named by a Blob prefix is copied, once per prefix.
ADAPTER_CACHE = Path("/workspace/adapters") if Path("/workspace").is_dir() else Path.home() / ".cache" / "fideon-adapters"


#: The files a saved PEFT LoRA adapter keeps its weights in, either of which vLLM loads.
ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def adapter_weights(folder: Path) -> Path | None:
    """The adapter weights file in ``folder``, when one is there and not empty."""
    for name in ADAPTER_WEIGHT_FILES:
        path = folder / name
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def prepare_adapter(adapter: str, client: BlobClient, config: RunnerConfig) -> str:
    """A local LoRA adapter directory the engine can load, checked.

    ``adapter`` is a local directory or a Blob prefix (copied to
    :data:`ADAPTER_CACHE`). Refused when it holds no ``adapter_config.json``,
    when its rank is above the engine's ``max_lora_rank``, or when the engine
    is configured without LoRA - each would otherwise fail at engine start or,
    worse, run the bare base and report it as the adapter.
    """
    import re

    local = Path(adapter)
    if not local.is_dir():
        target = ADAPTER_CACHE / re.sub(r"[^A-Za-z0-9._-]+", "_", adapter.strip("/"))
        # Copied again unless the weights are there too: a copy cut short leaves the config, and was reused.
        if not ((target / "adapter_config.json").is_file() and adapter_weights(target)):
            copied = client.download_dir(adapter, target)
            log.info("copied adapter %s (%d file(s)) to %s", adapter, copied, target)
        local = target
    config_file = local / "adapter_config.json"
    if not config_file.is_file():
        raise ModelRunnerError(
            f"{adapter} holds no adapter_config.json, so it is not a LoRA adapter. Point --adapter at "
            "a checkpoint folder (.../checkpoint-N) or the run's adapter folder."
        )
    if not adapter_weights(local):
        # 2026-11-09: a pod checkpoint held its config and a half-copied adapter_model.safetensors.part; the engine
        # started, and every row failed alone with "doesn't contain tensors", ten minutes in.
        partial = sorted(path.name for path in local.glob("*.part"))
        raise ModelRunnerError(
            f"{adapter} holds adapter_config.json but no adapter weights ({' or '.join(ADAPTER_WEIGHT_FILES)})"
            + (f"; only {', '.join(partial)}, a copy that never finished" if partial else "")
            + ". Copy the adapter again, or point --adapter at its Blob prefix."
        )
    rank = int(json.loads(config_file.read_text(encoding="utf-8")).get("r") or 0)
    if rank > config.max_lora_rank:
        raise ModelRunnerError(
            f"{adapter} is a rank-{rank} adapter, above the engine's max_lora_rank "
            f"{config.max_lora_rank} (configs/inference/vllm_serving.yaml)."
        )
    if not config.enable_lora:
        raise ModelRunnerError(
            "the engine is configured with enable_lora: false, so the adapter would be ignored "
            "and the bare base model would answer. Set enable_lora: true to extract with --adapter."
        )
    return str(local.resolve())


def adapter_label(adapter: str) -> str:
    """``base+<run>-<checkpoint>``: where results with this adapter are filed."""
    import re

    parts = [part for part in Path(adapter).parts[-2:] if part not in ("", "/", "\\")]
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", "-".join(parts)).strip("-") or "adapter"
    return f"base+{name}"


def generate(
    model: LoadedModel,
    messages: list[dict[str, Any]],
    *,
    adapter: str | None = None,
    want_logprobs: bool = True,
    json_schema: dict[str, Any] | None = None,
    max_new_tokens: int | None = None,
) -> Generation:
    """Generate from prepared messages.

    Args:
        adapter: per-type LoRA to apply for this request. ``None`` means
            Foundation-only — the classifier's low-confidence fallback path
            (arch §4a), not an error.
        json_schema: the resolved target schema to constrain this request to.
            Per request because it is per document type.
        max_new_tokens: this request's answer limit (common.config.answer_cap),
            never above the configured one.
    """
    import time

    config = _request_config(model.config, json_schema, max_new_tokens)
    adapter = _adapter_for(model, adapter)
    started = time.perf_counter()
    try:
        result = model.backend.generate(messages, config, adapter=adapter)
    except NotImplementedError:
        raise
    except ModelRunnerError:
        # Keep the subclass (e.g. ModelTransportError): a window that never
        # reached the model must stay distinguishable from one read badly.
        raise
    except Exception as exc:
        raise ModelRunnerError(f"generation failed for {model.tag}: {exc}") from exc

    result.latency_ms = round((time.perf_counter() - started) * 1000, 1)
    if not result.generation_fingerprint:
        result.generation_fingerprint = model.config.fingerprint()

    if want_logprobs:
        result.assert_logprobs()
    if result.truncated():
        log.warning(
            "generation for %s was cut off (%s) — output may be incomplete. On a long "
            "Loss Run this silently drops claim rows, which per-field confidence cannot detect.",
            model.tag, result.finish_reason,
        )
    return result


#: Pass as ``adapter`` to read with the engine's weights alone: no LoRA, and
#: not the model's default adapter either (``None`` means that default).
NO_ADAPTER = ""


def _adapter_for(model: LoadedModel, adapter: str | None) -> str | None:
    """The LoRA a request is run with: its own, the model's default when it names
    none, or nothing at all for :data:`NO_ADAPTER`."""
    if adapter is None:
        return model.default_adapter
    return adapter or None


def _request_config(
    config: RunnerConfig, json_schema: dict[str, Any] | None, max_new_tokens: int | None,
) -> RunnerConfig:
    """The config for one request: its schema, and its answer limit when it has one."""
    import dataclasses

    changes: dict[str, Any] = {}
    if json_schema:
        changes["json_schema"] = json_schema
    if max_new_tokens:
        changes["max_new_tokens"] = min(int(max_new_tokens), int(config.max_new_tokens))
    return dataclasses.replace(config, **changes) if changes else config


def generate_batch(
    model: LoadedModel,
    requests: list[tuple[list[dict[str, Any]], dict[str, Any] | None]],
    *,
    adapter: str | None = None,
    want_logprobs: bool = True,
) -> list[Generation | ModelRunnerError]:
    """Several independent generations, run together where the backend can.

    ``requests`` is ``[(messages, json_schema), ...]`` — each constrained to its
    own schema, as a policy's windows are — or ``(messages, json_schema,
    max_new_tokens)`` with a per-request answer limit (common.config.answer_cap).
    One result per request, in order; a failed request is a
    :class:`ModelRunnerError` in its slot, never raised, so one window cannot
    lose the others. The checks :func:`generate` applies — logprobs present —
    apply to each result.
    """
    configs = [_request_config(model.config, request[1], request[2] if len(request) > 2 else None)
               for request in requests]
    raw = model.backend.generate_batch(
        [request[0] for request in requests], configs, adapter=_adapter_for(model, adapter)
    )
    return [_checked(model, result, want_logprobs) for result in raw]


def can_submit(model: LoadedModel) -> bool:
    """Whether ``model``'s backend answers requests one by one as they finish
    (:func:`submit_generation`), rather than only a whole batch at a time."""
    return model.backend.supports_submit()


def submit_generation(
    model: LoadedModel,
    request: tuple[Any, ...],
    *,
    adapter: str | None = None,
    want_logprobs: bool = True,
) -> Future:
    """One request of :func:`generate_batch`'s form, sent now.

    A future of its :class:`Generation` or of the :class:`ModelRunnerError`
    that failed it, checked as :func:`generate_batch` checks each result. Only
    for a backend that :func:`can_submit`.
    """
    import time

    config = _request_config(model.config, request[1], request[2] if len(request) > 2 else None)
    started = time.perf_counter()
    sent = model.backend.submit(request[0], config, adapter=_adapter_for(model, adapter))
    checked: Future = Future()

    def finish(done: Future) -> None:
        try:
            result = done.result()
        except Exception as exc:  # noqa: BLE001 - a failed request is its own result
            result = exc
        try:
            if isinstance(result, Generation) and result.latency_ms is None:
                result.latency_ms = round((time.perf_counter() - started) * 1000, 1)
            checked.set_result(_checked(model, result, want_logprobs))
        except Exception as exc:  # noqa: BLE001 - the returned future MUST settle, or a reader
            # (_read_as_answered) waits on it forever: add_done_callback swallows a raise here.
            checked.set_result(
                result if isinstance(result, ModelRunnerError)
                else ModelRunnerError(f"generation result handling failed for {model.tag}: {exc}"))

    sent.add_done_callback(finish)
    return checked


def _checked(model: LoadedModel, result: Any, want_logprobs: bool) -> Generation | ModelRunnerError:
    """One backend result as the pipeline takes it: an error as a
    :class:`ModelRunnerError`, a generation fingerprinted, with its logprobs."""
    if isinstance(result, Exception):
        return (result if isinstance(result, ModelRunnerError)
                else ModelRunnerError(f"generation failed for {model.tag}: {result}"))
    if not result.generation_fingerprint:
        result.generation_fingerprint = model.config.fingerprint()
    if want_logprobs and not result.has_logprobs:
        try:
            result.assert_logprobs()
        except ModelRunnerError as exc:
            return exc
    return result
