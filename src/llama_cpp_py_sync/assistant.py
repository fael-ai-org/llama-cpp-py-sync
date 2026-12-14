"""Paired Gemma 4 MTP contexts; draft tokens always require target verification."""
from __future__ import annotations

import math
import os
from concurrent.futures import CancelledError
from dataclasses import dataclass
from threading import Lock
from typing import Protocol, runtime_checkable


@runtime_checkable
class AssistantTarget(Protocol):
    """Owned native model interface used by a paired assistant.

    Implementations own their model/context/vocabulary and their native binding
    objects. Registration must prevent target closure until every registered
    assistant is released. Operations require exclusive caller access.
    """

    def _register_assistant_head(self, head): ...
    def _unregister_assistant_head(self, head): ...
    def _model_metadata(self): ...
    def _record_evaluated_tokens(self, tokens, position): ...
    def _configure_generation_sampler(self, *args, **kwargs): ...
    def _set_abort_callback(self, *args, **kwargs): ...
    def _sample_token(self, *args, **kwargs): ...
    def _eval_tokens(self, *args, **kwargs): ...
    def _clear_context_state(self): ...
    def tokenize(self, *args, **kwargs): ...
    def close(self): ...


@dataclass(frozen=True)
class VerifiedDraft:
    """Target-confirmed tokens plus its sampled continuation, never raw drafts."""

    accepted_tokens: tuple
    next_token: int | None
    finished: bool
    proposed_tokens: int


class GemmaAssistant:
    """Borrow a live Gemma 4 target and own its compatible assistant head.

    Create this context before evaluating the target prompt. ``propose`` uses
    the target's last captured hidden row and a token sampled by the target.
    It returns candidate IDs, not accepted output. The caller must verify them
    with the target before displaying or committing them.

    Context operations require exclusive caller access, like ``Llama`` itself.
    Close the assistant before closing the target. No target state is freed by
    this owner, and no native pointer or hidden row escapes through this API.
    """

    _REQUIRED = (
        'llama_model_default_params', 'llama_model_load_from_file', 'llama_model_free',
        'llama_context_default_params', 'llama_init_from_model', 'llama_free',
        'llama_model_n_embd_out', 'llama_get_ctx_other', 'llama_set_embeddings_nextn',
        'llama_get_embeddings_nextn_ith', 'llama_batch_ext_init', 'llama_batch_ext_free',
        'llama_batch_ext_clear', 'llama_batch_ext_add_token', 'llama_batch_ext_set_embd_state',
        'llama_batch_ext_set_pos', 'llama_batch_ext_set_output_logits',
        'llama_batch_ext_set_output_embd', 'llama_process', 'llama_sampler_init_greedy',
        'llama_sampler_sample', 'llama_sampler_free', 'llama_get_memory',
        'llama_memory_seq_pos_max', 'llama_n_ctx', 'llama_n_batch', 'llama_n_ubatch',
        'llama_vocab_n_tokens', 'llama_vocab_is_eog', 'llama_set_abort_callback',
    )

    def __init__(self, target, model_path, *, n_gpu_layers=0, n_threads=None):
        from .llama import Llama

        self._model = self._ctx = None
        self._target = None
        self._capture = False
        self._continuation_hidden = self._continuation_position = None
        self._generation_active = False
        self._last_generation_stats = None
        self._lock = Lock()
        if (any(getattr(target, name, None) is None for name in ('_ctx', '_model', '_lib', '_ffi'))
                or not isinstance(target, AssistantTarget)):
            raise ValueError('A live assistant-capable native target is required')
        if type(n_gpu_layers) is not int or not -1 <= n_gpu_layers <= 2**31 - 1:
            raise ValueError('Invalid assistant GPU layer count')
        if n_threads is not None and (type(n_threads) is not int or not 1 <= n_threads <= 1024):
            raise ValueError('Invalid assistant thread count')
        path = os.fspath(model_path)
        if not isinstance(path, str) or '\x00' in path or not os.path.isfile(path):
            raise ValueError('An existing assistant model file is required')
        self._lib, self._ffi = target._lib, target._ffi
        if target._ctx == self._ffi.NULL or target._model == self._ffi.NULL:
            raise ValueError('A live Llama target is required')
        if target._vocab is None or target._vocab == self._ffi.NULL:
            raise ValueError('The target vocabulary is unavailable')
        if any(not callable(getattr(self._lib, name, None)) for name in self._REQUIRED):
            raise NotImplementedError('The runtime lacks the paired MTP interface')
        self._target = target
        try:
            target._register_assistant_head(self)
            if target._model_metadata().get('general.architecture') != 'gemma4':
                raise ValueError('A Gemma 4 target is required')
            model_params = self._lib.llama_model_default_params()
            model_params.n_gpu_layers = 2**31 - 1 if n_gpu_layers == -1 else n_gpu_layers
            self._model = self._lib.llama_model_load_from_file(path.encode('utf-8'), model_params)
            if self._model == self._ffi.NULL:
                self._model = None
                raise RuntimeError('Failed to load assistant model')
            if Llama._model_metadata(self).get('general.architecture') != 'gemma4-assistant':
                raise ValueError('A Gemma 4 assistant head is required')
            self._width = int(self._lib.llama_model_n_embd_out(self._model))
            if (not 0 < self._width <= 1048576
                    or self._width != int(self._lib.llama_model_n_embd_out(target._model))):
                raise ValueError('Assistant and target hidden widths differ')
            ctx_params = self._lib.llama_context_default_params()
            ctx_params.ctx_type = 1  # LLAMA_CONTEXT_TYPE_MTP
            ctx_params.ctx_other = target._ctx
            ctx_params.n_ctx = self._lib.llama_n_ctx(target._ctx)
            ctx_params.n_batch = self._lib.llama_n_batch(target._ctx)
            ctx_params.n_ubatch = self._lib.llama_n_ubatch(target._ctx)
            ctx_params.n_seq_max = 1
            ctx_params.n_rs_seq = 0
            if n_threads is not None:
                ctx_params.n_threads = ctx_params.n_threads_batch = n_threads
            self._ctx = self._lib.llama_init_from_model(self._model, ctx_params)
            if self._ctx == self._ffi.NULL:
                self._ctx = None
                raise RuntimeError('Failed to create assistant context')
            if self._lib.llama_get_ctx_other(self._ctx) != target._ctx:
                raise RuntimeError('Assistant context did not retain the target')
            self._lib.llama_set_embeddings_nextn(target._ctx, True, True)
            self._capture = True
            self._lib.llama_set_embeddings_nextn(self._ctx, True, True)
        except BaseException:
            self.close()
            raise

    def _hidden(self, context, index=-1):
        row = self._lib.llama_get_embeddings_nextn_ith(context, index)
        if row == self._ffi.NULL:
            raise RuntimeError('Evaluate the target after creating its assistant')
        values = [float(row[i]) for i in range(self._width)]
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError('Nonfinite native assistant state')
        return self._ffi.new('float[]', values)

    def propose(self, token_id, *, n_draft=4, cancel_callback=None):
        """Return greedy candidate IDs following a target-sampled token.

        This does not append candidates to target KV or accept them as output.
        A candidate EOG is included and ends the proposal. The shared KV position
        remains fixed for all Gemma assistant steps, as required by its model.
        """
        return self._propose(token_id, n_draft=n_draft, cancel_callback=cancel_callback)

    def _propose(self, token_id, *, n_draft=4, cancel_callback=None, _from_generation=False):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Assistant context is busy')
        from .llama import Llama

        batch = sampler = None
        callback_installed = False
        try:
            if self._generation_active and not _from_generation:
                raise RuntimeError('Assistant generation is active')
            target = self._target
            if self._ctx is None or target is None:
                raise RuntimeError('Assistant context is closed')
            if type(token_id) is not int or not 0 <= token_id < target.n_vocab:
                raise ValueError('Invalid target token')
            if type(n_draft) is not int or not 1 <= n_draft <= 4096:
                raise ValueError('Invalid draft length')
            if cancel_callback is not None and not callable(cancel_callback):
                raise TypeError('cancel_callback must be callable')
            if self._lib.llama_vocab_is_eog(target._vocab, token_id):
                return ()
            memory = self._lib.llama_get_memory(target._ctx)
            if memory == self._ffi.NULL:
                raise RuntimeError('Target memory is unavailable')
            position = int(self._lib.llama_memory_seq_pos_max(memory, 0)) + 1
            if not 0 < position < int(self._lib.llama_n_ctx(target._ctx)):
                raise ValueError('Target must have evaluated input and remaining context')
            # Verification also needs space for the target-sampled input token.
            n_draft = min(n_draft, int(self._lib.llama_n_ctx(target._ctx)) - position - 1,
                          int(self._lib.llama_n_batch(target._ctx)) - 1)
            if n_draft <= 0:
                return ()
            hidden = (self._continuation_hidden if self._continuation_position == position
                      and self._continuation_hidden is not None else self._hidden(target._ctx))
            pos = self._ffi.new('llama_pos[]', [position])
            embd = self._ffi.new('struct llama_embd *')
            embd.n_rows, embd.n_embd = 1, self._width
            batch = self._lib.llama_batch_ext_init(self._ctx)
            sampler = self._lib.llama_sampler_init_greedy()
            if batch == self._ffi.NULL or sampler == self._ffi.NULL:
                raise RuntimeError('Failed to allocate assistant request')
            if cancel_callback is not None:
                callback_installed = True
                Llama._set_abort_callback(self, cancel_callback)
            result = []
            for _ in range(n_draft):
                if cancel_callback is not None and cancel_callback():
                    raise CancelledError('Assistant generation cancelled')
                self._lib.llama_batch_ext_clear(batch)
                index = int(self._lib.llama_batch_ext_add_token(batch, 0, token_id))
                if index < 0:
                    raise RuntimeError('Failed to add assistant input')
                embd.data = hidden
                if not all((
                    self._lib.llama_batch_ext_set_embd_state(batch, index, embd[0]),
                    self._lib.llama_batch_ext_set_pos(batch, index, pos),
                    self._lib.llama_batch_ext_set_output_logits(batch, index, True),
                    self._lib.llama_batch_ext_set_output_embd(batch, index, True),
                )):
                    raise RuntimeError('Failed to prepare assistant input')
                code = int(self._lib.llama_process(self._ctx, 1, batch))  # LLAMA_PROCESS_TYPE_DECODE
                if code != 0:
                    if code == 2 and cancel_callback is not None and cancel_callback():
                        raise CancelledError('Assistant generation cancelled')
                    from .llama import NativeDecodeError
                    raise NativeDecodeError(code)
                token_id = int(self._lib.llama_sampler_sample(sampler, self._ctx, 0))
                if not 0 <= token_id < target.n_vocab:
                    raise RuntimeError('Invalid native assistant token')
                result.append(token_id)
                if self._lib.llama_vocab_is_eog(target._vocab, token_id):
                    break
                hidden = self._hidden(self._ctx, 0)
            return tuple(result)
        finally:
            try:
                if callback_installed:
                    Llama._set_abort_callback(self, None)
            finally:
                try:
                    if batch is not None and batch != self._ffi.NULL:
                        self._lib.llama_batch_ext_free(batch)
                finally:
                    try:
                        if sampler is not None and sampler != self._ffi.NULL:
                            self._lib.llama_sampler_free(sampler)
                    finally:
                        self._lock.release()

    def verify_tokens(self, token_id, candidates, *, cancel_callback=None):
        """Verify candidates in one target batch and discard rejected KV entries.

        ``token_id`` must be a token already sampled by the target. Each draft
        is compared with a fresh sample from the target's configured sampler.
        Sampling never depends on the assistant's probability, so candidates
        cannot become output merely because the assistant proposed them.

        The result includes the verified prefix and the target's next sampled
        token. Pass that continuation to the next proposal/verification step;
        do not sample it a second time. An unrecoverable native decode/rollback
        error clears target state and raises rather than retaining rejected KV.
        """
        return self._verify_tokens(token_id, candidates, cancel_callback=cancel_callback)

    def _verify_tokens(self, token_id, candidates, *, cancel_callback=None, _from_generation=False):
        from .llama import Llama

        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Assistant context is busy')
        batch = None
        callback_installed = dirty = False
        target = self._target
        try:
            if self._generation_active and not _from_generation:
                raise RuntimeError('Assistant generation is active')
            if self._ctx is None or target is None:
                raise RuntimeError('Assistant context is closed')
            if type(token_id) is not int or not 0 <= token_id < target.n_vocab:
                raise ValueError('Invalid target token')
            if not isinstance(candidates, (tuple, list)) or len(candidates) > 4096:
                raise ValueError('Invalid assistant candidates')
            if any(type(token) is not int or not 0 <= token < target.n_vocab for token in candidates):
                raise ValueError('Invalid assistant candidate token')
            if cancel_callback is not None and not callable(cancel_callback):
                raise TypeError('cancel_callback must be callable')
            if any(self._lib.llama_vocab_is_eog(target._vocab, token) for token in candidates[:-1]):
                raise ValueError('Assistant EOG must end the candidate list')
            if self._lib.llama_vocab_is_eog(target._vocab, token_id):
                if candidates:
                    raise ValueError('Candidates cannot follow target EOG')
                self._continuation_hidden = self._continuation_position = None
                return VerifiedDraft((), None, True, 0)
            for symbol in ('llama_memory_seq_rm', 'llama_memory_clear'):
                if not callable(getattr(self._lib, symbol, None)):
                    raise NotImplementedError('The runtime lacks target verification recovery')
            if target._sampler is None or target._sampler == self._ffi.NULL:
                raise ValueError('Configure the target sampler before verification')
            memory = self._lib.llama_get_memory(target._ctx)
            if memory == self._ffi.NULL:
                raise RuntimeError('Target memory is unavailable')
            position = int(self._lib.llama_memory_seq_pos_max(memory, 0)) + 1
            inputs = (token_id, *candidates)
            if (position <= 0 or position + len(inputs) > int(self._lib.llama_n_ctx(target._ctx))
                    or len(inputs) > int(self._lib.llama_n_batch(target._ctx))):
                raise ValueError('Verification exceeds target batch or context capacity')
            if cancel_callback is not None and cancel_callback():
                raise CancelledError('Assistant verification cancelled')
            batch = self._lib.llama_batch_ext_init(target._ctx)
            if batch == self._ffi.NULL:
                raise RuntimeError('Failed to allocate target verification')
            positions = []
            for offset, token in enumerate(inputs):
                index = int(self._lib.llama_batch_ext_add_token(batch, 0, token))
                if index < 0:
                    raise RuntimeError('Failed to add target verification token')
                pos = self._ffi.new('llama_pos[]', [position + offset])
                positions.append(pos)
                if not all((
                    self._lib.llama_batch_ext_set_pos(batch, index, pos),
                    self._lib.llama_batch_ext_set_output_logits(batch, index, True),
                    self._lib.llama_batch_ext_set_output_embd(batch, index, True),
                )):
                    raise RuntimeError('Failed to prepare target verification')
            if cancel_callback is not None:
                callback_installed = True
                target._set_abort_callback(cancel_callback)
            dirty = True
            code = int(self._lib.llama_process(target._ctx, 1, batch))
            if code != 0:
                if code == 2 and cancel_callback is not None and cancel_callback():
                    raise CancelledError('Assistant verification cancelled')
                from .llama import NativeDecodeError
                raise NativeDecodeError(code)
            accepted = [token_id]
            next_token = None
            finished = False
            for row in range(len(inputs)):
                if cancel_callback is not None and cancel_callback():
                    raise CancelledError('Assistant verification cancelled')
                actual = int(self._lib.llama_sampler_sample(target._sampler, target._ctx, row))
                if not 0 <= actual < target.n_vocab:
                    raise RuntimeError('Invalid native target token')
                if self._lib.llama_vocab_is_eog(target._vocab, actual):
                    finished = True
                    break
                if row == len(candidates) or actual != candidates[row]:
                    next_token = actual
                    break
                accepted.append(actual)
            hidden = None if finished else self._hidden(target._ctx, len(accepted) - 1)
            keep_end = position + len(accepted)
            if keep_end < position + len(inputs):
                if not self._lib.llama_memory_seq_rm(memory, 0, keep_end, -1):
                    raise RuntimeError('Target cannot discard rejected assistant state')
            target._record_evaluated_tokens(accepted, position)
            self._continuation_hidden, self._continuation_position = hidden, keep_end
            dirty = False
            return VerifiedDraft(tuple(accepted), next_token, finished, len(candidates))
        finally:
            try:
                if callback_installed:
                    Llama._set_abort_callback(target, None)
            finally:
                try:
                    if dirty:
                        self._continuation_hidden = self._continuation_position = None
                        target._clear_context_state()
                finally:
                    try:
                        if batch is not None and batch != self._ffi.NULL:
                            self._lib.llama_batch_ext_free(batch)
                    finally:
                        self._lock.release()

    @property
    def last_generation_stats(self):
        """Content-free progress for the latest verified-token generation."""
        return dict(self._last_generation_stats) if self._last_generation_stats is not None else None

    def generate_tokens(self, prompt, *, max_tokens=256, n_draft=4, temperature=0.8,
                        top_k=40, top_p=0.95, min_p=0.05, repeat_penalty=1.1,
                        repeat_last_n=64, seed=None, grammar=None, grammar_root='root',
                        response_format=None, cancel_callback=None, on_progress=None,
                        frequency_penalty=0.0, presence_penalty=0.0):
        """Stream target-verified token IDs for an already-rendered native prompt.

        The native tokenizer parses registered special tokens. All output IDs
        come from the target's configured sampler; draft mismatches are never
        emitted. Closing a partially consumed iterator clears its target state.
        While the iterator is active, close it before closing or reusing the pair.
        """
        from .constraints import resolve_grammar

        if not isinstance(prompt, str):
            raise TypeError('prompt must be a string')
        if type(max_tokens) is not int or not 0 <= max_tokens <= 2**31 - 1:
            raise ValueError('Invalid output token count')
        if type(n_draft) is not int or not 1 <= n_draft <= 4096:
            raise ValueError('Invalid draft length')
        for name, value, lower, upper in (
            ('temperature', temperature, 0, math.inf), ('top_p', top_p, 0, 1),
            ('min_p', min_p, 0, 1), ('repeat_penalty', repeat_penalty, 0, math.inf),
            ('frequency_penalty', frequency_penalty, -math.inf, math.inf),
            ('presence_penalty', presence_penalty, -math.inf, math.inf),
        ):
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or not lower <= value <= upper or (name == 'repeat_penalty' and value == 0)):
                raise ValueError('Invalid ' + name)
        if type(top_k) is not int or not 0 <= top_k <= 2**31 - 1:
            raise ValueError('Invalid top_k')
        if type(repeat_last_n) is not int or not -1 <= repeat_last_n <= 2**31 - 1:
            raise ValueError('Invalid repeat_last_n')
        if seed is not None and (type(seed) is not int or not -1 <= seed <= 2**32 - 1):
            raise ValueError('Invalid seed')
        if cancel_callback is not None and not callable(cancel_callback):
            raise TypeError('cancel_callback must be callable')
        if on_progress is not None and not callable(on_progress):
            raise TypeError('on_progress must be callable')
        resolved, root = resolve_grammar(grammar, grammar_root, response_format)
        return self._generate_verified(prompt, max_tokens, n_draft, cancel_callback, on_progress,
            (temperature, top_k, top_p, min_p, repeat_penalty, repeat_last_n, seed, resolved, root,
             frequency_penalty, presence_penalty))

    def _generate_verified(self, prompt, max_tokens, n_draft, cancel_callback, on_progress, sampling):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Assistant context is busy')
        try:
            if self._generation_active:
                raise RuntimeError('Assistant generation is active')
            if self._ctx is None or self._target is None:
                raise RuntimeError('Assistant context is closed')
            self._generation_active = True
            target = self._target
        finally:
            self._lock.release()
        stats = {'status': 'running', 'proposed_tokens': 0, 'accepted_drafts': 0,
                 'target_verified_tokens': 0, 'delivered_tokens': 0, 'verification_batches': 0,
                 'stop_reason': None}
        self._last_generation_stats = stats
        completed = callback_installed = touched_target = False
        try:
            if not max_tokens:
                stats['stop_reason'] = 'output_limit'
                completed = True
                return
            if cancel_callback is not None and cancel_callback():
                raise CancelledError('Assistant generation cancelled')
            tokens = target.tokenize(prompt, add_special=True, parse_special=True)
            if not tokens or len(tokens) + max_tokens > int(self._lib.llama_n_ctx(target._ctx)):
                raise ValueError('Prompt and output exceed target context capacity')
            for symbol in ('llama_memory_seq_rm', 'llama_memory_clear'):
                if not callable(getattr(self._lib, symbol, None)):
                    raise NotImplementedError('The runtime lacks target verification recovery')
            touched_target = True
            self._continuation_hidden = self._continuation_position = None
            target._configure_generation_sampler(*sampling[:9],
                frequency_penalty=sampling[9], presence_penalty=sampling[10])
            target._clear_context_state()
            if cancel_callback is not None:
                callback_installed = True
                target._set_abort_callback(cancel_callback)
            from .llama import NativeDecodeError
            try:
                batch_size = int(self._lib.llama_n_batch(target._ctx))
                if batch_size < 1:
                    raise ValueError('Invalid target prefill batch')
                position = 0
                if on_progress is not None:
                    on_progress(0, len(tokens))
                while position < len(tokens):
                    if cancel_callback is not None and cancel_callback():
                        raise CancelledError('Assistant prefill cancelled')
                    chunk = tokens[position:position + batch_size]
                    end = target._eval_tokens(chunk, position)
                    if end != position + len(chunk):
                        raise RuntimeError('Target prefill did not advance the admitted batch')
                    position = end
                    if on_progress is not None:
                        on_progress(position, len(tokens))
            except NativeDecodeError as error:
                if error.code == 2 and cancel_callback is not None and cancel_callback():
                    raise CancelledError('Assistant prefill cancelled') from error
                raise
            if callback_installed:
                target._set_abort_callback(None)
                callback_installed = False
            token_id = int(target._sample_token())
            count = 0
            while count < max_tokens:
                if cancel_callback is not None and cancel_callback():
                    raise CancelledError('Assistant generation cancelled')
                if self._lib.llama_vocab_is_eog(target._vocab, token_id):
                    stats['stop_reason'] = 'eog'
                    completed = True
                    return
                wanted = min(n_draft, max_tokens - count - 1)
                candidates = (self._propose(token_id, n_draft=wanted, cancel_callback=cancel_callback,
                                            _from_generation=True) if wanted else ())
                result = self._verify_tokens(token_id, candidates, cancel_callback=cancel_callback,
                                              _from_generation=True)
                stats['proposed_tokens'] += result.proposed_tokens
                stats['accepted_drafts'] += len(result.accepted_tokens) - 1
                stats['target_verified_tokens'] += len(result.accepted_tokens)
                stats['verification_batches'] += 1
                count += len(result.accepted_tokens)
                for token in result.accepted_tokens:
                    if cancel_callback is not None and cancel_callback():
                        raise CancelledError('Assistant generation cancelled')
                    stats['delivered_tokens'] += 1
                    yield token
                if result.finished or count >= max_tokens:
                    stats['stop_reason'] = 'eog' if result.finished else 'output_limit'
                    completed = True
                    return
                if result.next_token is None:
                    raise RuntimeError('Target verification did not supply a continuation')
                token_id = result.next_token
        except CancelledError:
            stats['status'] = 'cancelled'
            stats['stop_reason'] = 'cancelled'
            raise
        except GeneratorExit:
            stats['status'] = 'abandoned'
            stats['stop_reason'] = 'consumer_closed'
            raise
        except BaseException:
            stats['status'] = 'error'
            stats['stop_reason'] = 'decode_error'
            raise
        finally:
            try:
                if callback_installed:
                    target._set_abort_callback(None)
            finally:
                try:
                    if not completed and touched_target:
                        self._continuation_hidden = self._continuation_position = None
                        target._clear_context_state()
                    if completed:
                        stats['status'] = 'completed'
                finally:
                    with self._lock:
                        self._generation_active = False

    def close(self):
        """Release the assistant before releasing its borrowed target."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Assistant context is busy')
        try:
            if self._generation_active:
                raise RuntimeError('Close the active assistant iterator first')
            self._continuation_hidden = self._continuation_position = None
            if self._ctx is not None:
                self._lib.llama_free(self._ctx)
                self._ctx = None
            if self._model is not None:
                self._lib.llama_model_free(self._model)
                self._model = None
            if self._target is not None:
                if self._capture:
                    self._lib.llama_set_embeddings_nextn(self._target._ctx, False, True)
                    self._capture = False
                self._target._unregister_assistant_head(self)
                self._target = None
        finally:
            self._lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if hasattr(self, '_lock'):
            self.close()
