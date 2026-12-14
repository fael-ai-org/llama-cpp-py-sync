"""Confidence-based masked refinement through the public llama.cpp C API.

Unlike autoregressive generation, each step evaluates the complete noncausal
sequence and selects which masked positions become stable. No intermediate
draft is returned as generated text.
"""
from __future__ import annotations

import math
from concurrent.futures import CancelledError

import numpy as np


def _sample(logits, temperature, top_k, top_p, rng):
    scores = np.asarray(logits, dtype=np.float64)
    if np.isnan(scores).any() or np.isposinf(scores).any() or not np.isfinite(scores).any():
        raise RuntimeError("Diffusion logits contain no valid probability distribution")
    if temperature == 0:
        token = int(np.argmax(scores))
        with np.errstate(under="ignore"):
            probabilities = np.exp(scores - scores[token])
        return token, float(1.0 / probabilities.sum())
    ids = np.arange(len(scores))
    if 0 < top_k < len(scores):
        ids = np.argpartition(scores, -top_k)[-top_k:]
        scores = scores[ids]
    with np.errstate(over="ignore", under="ignore"):
        probabilities = np.exp((scores - scores.max()) / temperature)
    probabilities /= probabilities.sum()
    if top_p < 1:
        order = np.argsort(-probabilities, kind="stable")
        keep = int(np.searchsorted(np.cumsum(probabilities[order]), top_p)) + 1
        order = order[:keep]
        ids, probabilities = ids[order], probabilities[order]
        probabilities /= probabilities.sum()
    selected = int(rng.choice(len(ids), p=probabilities))
    return int(ids[selected]), float(probabilities[selected])


def diffusion_capacity(model, *, max_logits_bytes=512 * 1024 * 1024, cancel_callback=None):
    """Bound output rows using the actual loaded encoder, never version guesses.

    A two-token probe fits the conservative budget before output selection is
    trusted. The result is cached only for this exact live context and embedding
    mode. Older native encoders retain full-sequence allocation accounting.
    """
    if type(max_logits_bytes) is not int or max_logits_bytes <= 0:
        raise ValueError('max_logits_bytes must be positive')
    if cancel_callback is not None and not callable(cancel_callback):
        raise TypeError('Diffusion callbacks must be callable')
    lib, ffi = model._lib, model._ffi
    if any(value is None or value == ffi.NULL for value in (model._ctx, model._model, model._vocab)):
        raise RuntimeError('Model context is unavailable')
    if not lib.llama_model_is_diffusion(model._model):
        raise ValueError('Model does not declare diffusion generation')
    if cancel_callback is not None and cancel_callback():
        raise CancelledError('Generation was cancelled')
    width = min(int(lib.llama_n_ctx(model._ctx)), int(lib.llama_n_batch(model._ctx)),
                int(lib.llama_n_ubatch(model._ctx)), 0x7FFFFFFF)
    vocabulary = int(lib.llama_vocab_n_tokens(model._vocab))
    if vocabulary <= 0:
        raise ValueError('Invalid diffusion vocabulary')
    rows = max_logits_bytes // (vocabulary * ffi.sizeof('float'))
    selected = False
    if not bool(getattr(model, '_embedding', False)):
        cached = getattr(model, '_diffusion_output_selection', None)
        if cached is not None and cached[0] is model._ctx:
            selected = cached[1]
        elif width >= 2 and rows >= 2:
            mask = int(lib.llama_vocab_mask(model._vocab))
            if not 0 <= mask < vocabulary:
                raise ValueError('Diffusion vocabulary has no valid mask token')
            batch = lib.llama_batch_init(2, 0, 1)
            try:
                model._clear_context_state()
                lib.llama_set_causal_attn(model._ctx, False)
                model._set_abort_callback(cancel_callback)
                batch.n_tokens = 2
                for i in range(2):
                    batch.token[i], batch.pos[i], batch.n_seq_id[i] = mask, i, 1
                    batch.seq_id[i][0], batch.logits[i] = 0, int(i == 1)
                status = lib.llama_decode(model._ctx, batch)
                if status in (0, 2) and cancel_callback is not None and cancel_callback():
                    raise CancelledError('Generation was cancelled')
                if status != 0:
                    raise RuntimeError('Diffusion capacity evaluation failed with code ' + str(status))
                first = lib.llama_get_logits(model._ctx)
                last = lib.llama_get_logits_ith(model._ctx, -1)
                if first == ffi.NULL or last == ffi.NULL:
                    raise RuntimeError('Native diffusion capacity logits are unavailable')
                offset = last - first
                if offset not in (0, vocabulary):
                    raise RuntimeError('Native diffusion capacity output count is invalid')
                selected = offset == 0
                model._diffusion_output_selection = (model._ctx, selected)
            finally:
                try:
                    model._set_abort_callback(None)
                finally:
                    try:
                        model._clear_context_state()
                    finally:
                        lib.llama_batch_free(batch)
    return {'max_sequence_tokens': width, 'logit_rows': rows, 'selected_outputs': selected}


def generate_diffusion(model, prompt, *, max_tokens=128, steps=None, temperature=0.0,
                       top_k=0, top_p=1.0, seed=None, stop_sequences=None,
                       cancel_callback=None, on_progress=None,
                       max_logits_bytes=512 * 1024 * 1024, return_details=False,
                       block_length=None):
    """Refine masks using a linear transfer schedule and selected-token confidence.

    The caller must serialize access to its model, as for other generation
    methods. Context and both batch widths must fit prompt plus output. Memory
    budget covers native logits, not model weights or graph memory. Selective
    allocation is used only after measuring this live context's native output.
    """
    if not isinstance(prompt, str):
        raise TypeError("Diffusion prompt must be text")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if block_length is not None and (type(block_length) is not int or not 1 <= block_length <= 0x7FFFFFFF):
        raise ValueError("block_length must be a bounded positive integer or None")
    block_width = min(max_tokens, block_length or max_tokens)
    blocks = (max_tokens + block_width - 1) // block_width
    steps = min(32, max_tokens) if steps is None else steps
    if type(steps) is not int or not blocks <= steps <= max_tokens:
        raise ValueError("steps must cover every output block and not exceed max_tokens")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if type(top_k) is not int or top_k < 0 or not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("Invalid diffusion sampling bounds")
    if seed is not None and (type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF):
        raise ValueError("seed must be an unsigned 32-bit integer or None")
    if type(max_logits_bytes) is not int or max_logits_bytes <= 0:
        raise ValueError("max_logits_bytes must be positive")
    for callback in (cancel_callback, on_progress):
        if callback is not None and not callable(callback):
            raise TypeError("Diffusion callbacks must be callable")
    if isinstance(stop_sequences, (str, bytes)):
        raise TypeError("Stop sequences must be a sequence of strings")
    stops = list(stop_sequences or [])
    if any(not isinstance(s, str) or not s for s in stops):
        raise ValueError("Stop sequences must be nonempty strings")
    lib, ffi = model._lib, model._ffi
    if any(value is None or value == ffi.NULL for value in (model._ctx, model._model, model._vocab)):
        raise RuntimeError("Model context is unavailable")
    if not lib.llama_model_is_diffusion(model._model):
        raise ValueError("Model does not declare diffusion generation")
    tokens = model.tokenize(prompt, add_special=True, parse_special=True)
    length = len(tokens) + max_tokens
    if not tokens or length > min(int(lib.llama_n_ctx(model._ctx)), int(lib.llama_n_batch(model._ctx)),
                                  int(lib.llama_n_ubatch(model._ctx)), 0x7FFFFFFF):
        raise ValueError("Diffusion requires the full prompt and output to fit context and batch widths")
    vocab_size = int(lib.llama_vocab_n_tokens(model._vocab))
    mask = int(lib.llama_vocab_mask(model._vocab))
    if not 0 <= mask < vocab_size:
        raise ValueError("Diffusion vocabulary has no valid mask token")
    capacity = diffusion_capacity(model, max_logits_bytes=max_logits_bytes, cancel_callback=cancel_callback)
    output_rows = max_tokens if capacity['selected_outputs'] else length
    if output_rows > capacity['logit_rows']:
        raise ValueError("Diffusion logits exceed the configured memory budget")
    metadata = ffi.new("char[]", 64)
    size = int(lib.llama_model_meta_val_str(model._model, b"diffusion.shift_logits", metadata, 64))
    if size >= 64:
        raise ValueError("Diffusion shift metadata exceeds its bound")
    shift = True  # Same absent-key convention as the upstream diffusion example.
    if size >= 0:
        value = ffi.string(metadata, size).decode("ascii").strip().lower()
        if value not in {"true", "false"}:
            raise ValueError("Invalid diffusion shift metadata")
        shift = value == "true"
    state = [int(t) for t in tokens] + [mask] * max_tokens
    prefix = len(tokens)
    rng = np.random.Generator(np.random.MT19937(seed))
    batch = lib.llama_batch_init(length, 0, 1)
    try:
        model._clear_context_state()
        lib.llama_set_causal_attn(model._ctx, False)
        model._set_abort_callback(cancel_callback)
        completed, finished = 0, False
        for block in range(blocks):
            offset = block * block_width
            stop = min(max_tokens, offset + block_width)
            block_start, block_end = len(tokens) + offset, len(tokens) + stop
            # Allocate the requested total steps proportionally, preserving at
            # least one transfer per block and never revisiting a fixed prefix.
            block_steps = steps * stop // max_tokens - steps * offset // max_tokens
            for step in range(block_steps):
                if cancel_callback is not None and cancel_callback():
                    raise CancelledError("Generation was cancelled")
                positions = [i for i in range(block_start, block_end) if state[i] == mask]
                if not positions:
                    break
                model._clear_context_state()
                batch.n_tokens = length
                # Keep full noncausal attention, selecting only the logits needed
                # for this refinement step. Native output indexes still refer to
                # original batch positions, including shifted last-prompt logits.
                rows = {max(0, i - 1) if shift else i for i in positions}
                for i, token in enumerate(state):
                    batch.token[i], batch.pos[i], batch.n_seq_id[i] = token, i, 1
                    batch.seq_id[i][0], batch.logits[i] = 0, int(not capacity['selected_outputs'] or i in rows)
                result = lib.llama_decode(model._ctx, batch)
                if result in (0, 2) and cancel_callback is not None and cancel_callback():
                    raise CancelledError("Generation was cancelled")
                if result != 0:
                    raise RuntimeError("Diffusion evaluation failed with code " + str(result))
                proposals = []
                for position in positions:
                    if cancel_callback is not None and cancel_callback():
                        raise CancelledError("Generation was cancelled")
                    row = max(0, position - 1) if shift else position
                    pointer = lib.llama_get_logits_ith(model._ctx, row)
                    if pointer == ffi.NULL:
                        raise RuntimeError("Native diffusion logits are unavailable")
                    logits = np.frombuffer(ffi.buffer(pointer, vocab_size * ffi.sizeof("float")), dtype=np.float32)
                    token, confidence = _sample(logits, temperature, top_k, top_p, rng)
                    proposals.append((confidence, position, token))
                count = len(positions) // (block_steps - step)
                proposals.sort(key=lambda item: (-item[0], item[1]))
                for _, position, token in proposals[:count]:
                    state[position] = token
                if on_progress is not None:
                    on_progress(completed + 1, steps)
                completed += 1
                # Only masked positions can change. An end token after a gap
                # cannot terminate refinement until the entire answer is fixed.
                while prefix < length and state[prefix] != mask:
                    if lib.llama_vocab_is_eog(model._vocab, state[prefix]):
                        break
                    prefix += 1
                if prefix < length and state[prefix] != mask:
                    finished = True
                    break
            if finished:
                break
        if cancel_callback is not None and cancel_callback():
            raise CancelledError("Generation was cancelled")
        generated = state[len(tokens):]
        reason = "output_limit"
        for i, token in enumerate(generated):
            if lib.llama_vocab_is_eog(model._vocab, token):
                generated = generated[:i]
                reason = "eog"
                break
        if mask in generated:
            raise RuntimeError("Diffusion finished with unresolved mask positions")
        text = model.detokenize(generated)
        ends = [text.find(stop) for stop in stops if stop in text]
        if ends:
            text = text[:min(ends)]
            reason = "stop_sequence"
        if return_details:
            return {"text": text, "input_tokens": len(tokens), "output_tokens": len(generated),
                    "stop_reason": reason}
        return text
    finally:
        try:
            model._set_abort_callback(None)
        finally:
            try:
                model._clear_context_state()
            finally:
                lib.llama_batch_free(batch)
