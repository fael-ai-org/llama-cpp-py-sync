"""Whole-prefix attention, capacity and failure-state contracts."""
import os
from types import SimpleNamespace
from unittest.mock import Mock

import cffi
import pytest

from llama_cpp_py_sync.llama import Llama, NativeDecodeError


def context():
    ffi = cffi.FFI()
    state = {'causal': True}
    batch = SimpleNamespace(n_tokens=0, token=[0] * 8, pos=[0] * 8,
                            n_seq_id=[0] * 8, seq_id=[[0] for _ in range(8)], logits=[0] * 8)
    lib = SimpleNamespace(
        llama_get_causal_attn=lambda _: state['causal'],
        llama_set_causal_attn=Mock(side_effect=lambda _, value: state.update(causal=value)),
        llama_synchronize=Mock(), llama_n_batch=lambda _: 8, llama_n_ubatch=lambda _: 8,
        llama_batch_init=Mock(return_value=batch), llama_batch_free=Mock(),
        llama_decode=Mock(return_value=0))
    model = SimpleNamespace(_model=1, _ctx=2, _embedding=False, n_ctx=8, n_seq_max=1,
                            n_vocab=16, _lib=lib, _ffi=ffi, _clear_context_state=Mock())
    return model, batch, state


def test_complete_prefix_is_one_bidirectional_batch_then_restores_causal():
    model, batch, state = context()
    def decode(ctx, actual):
        assert ctx == 2 and actual is batch and state['causal'] is False
        assert actual.n_tokens == 3
        assert actual.token[:3] == [2, 5, 7] and actual.pos[:3] == [0, 1, 2]
        assert actual.n_seq_id[:3] == [1, 1, 1] and actual.logits[:3] == [0, 0, 1]
        return 0
    model._lib.llama_decode.side_effect = decode
    assert Llama.prefill_prefix_tokens(model, [2, 5, 7]) == 3
    assert state['causal'] is True
    model._lib.llama_synchronize.assert_called_once_with(2)
    model._clear_context_state.assert_called_once()
    model._lib.llama_batch_free.assert_called_once_with(batch)


def test_declared_prefix_dispatches_prefill_and_keeps_answers_causal():
    model, batch, state = context()
    model._prefix_lm, model._n_batch = True, 8
    model._record_evaluated_tokens = Mock()
    calls = []
    model._lib.llama_decode.side_effect = lambda ctx, b: calls.append(
        (state['causal'], list(b.token[:b.n_tokens]), list(b.pos[:b.n_tokens]))) or 0
    assert Llama._eval_tokens(model, [2, 5], 0) == 2
    assert Llama._eval_tokens(model, [7], 2) == 3
    assert calls == [(False, [2, 5], [0, 1]), (True, [7], [2])]
    model._chat_cache_tokens, model._chat_cache_key = [2, 5, 7], 'same'
    assert Llama._prepare_chat_prefix(model, [2, 5, 7, 9], 'same') == (0, 'prefix_lm_full_prefill')
    assert model._chat_cache_tokens is None and model._chat_cache_key is None


@pytest.mark.parametrize('architecture,flag,expected', [
    (b'hrm_text', b'true', True), (b'hrm_text', b'false', False),
    (b'llama', b'true', False), (b'hrm_text', b'', False)])
def test_prefix_declaration_comes_from_native_metadata(architecture, flag, expected):
    model, _, _ = context()
    def metadata(_model, key, buffer, size):
        value = architecture if key == b'general.architecture' else flag
        model._ffi.memmove(buffer, value + b'\0', len(value) + 1)
        return len(value)
    model._lib.llama_model_meta_val_str = metadata
    assert Llama._detect_prefix_lm(model) is expected


@pytest.mark.parametrize('tokens', [[], [True], [1.5], [-1], [16], list(range(9))])
def test_invalid_prefix_preserves_existing_context(tokens):
    model, _, _ = context()
    with pytest.raises(ValueError):
        Llama.prefill_prefix_tokens(model, tokens)
    model._clear_context_state.assert_not_called()
    model._lib.llama_decode.assert_not_called()


@pytest.mark.parametrize('mode', ['closed', 'batch', 'ubatch', 'embedding', 'sequences',
                                 'noncausal', 'missing_api', 'allocation'])
def test_unsupported_prefix_never_mutates_context(mode):
    model, batch, state = context()
    if mode == 'closed':
        model._ctx = 0
    elif mode == 'batch':
        model._lib.llama_n_batch = lambda _: 1
    elif mode == 'ubatch':
        model._lib.llama_n_ubatch = lambda _: 1
    elif mode == 'embedding':
        model._embedding = True
    elif mode == 'sequences':
        model.n_seq_max = 2
    elif mode == 'noncausal':
        state['causal'] = False
    elif mode == 'missing_api':
        model._lib.llama_synchronize = None
    else:
        batch.token = model._ffi.NULL
    with pytest.raises((ValueError, RuntimeError)):
        Llama.prefill_prefix_tokens(model, [2, 5, 7])
    model._clear_context_state.assert_not_called()
    model._lib.llama_decode.assert_not_called()


@pytest.mark.parametrize('mode', ['decode', 'exception', 'synchronize', 'cancel_before', 'cancel_after'])
def test_failed_prefix_clears_partial_state_and_restores_attention(mode):
    model, batch, state = context()
    cancel = Mock(side_effect=[mode == 'cancel_before', mode == 'cancel_after'])
    if mode == 'decode':
        model._lib.llama_decode.return_value = 2
    elif mode == 'exception':
        model._lib.llama_decode.side_effect = RuntimeError('decode failed')
    elif mode == 'synchronize':
        model._lib.llama_synchronize.side_effect = RuntimeError('synchronize failed')
    with pytest.raises((NativeDecodeError, RuntimeError)):
        Llama.prefill_prefix_tokens(model, [2, 5, 7], cancel_callback=cancel)
    assert state['causal'] is True
    if mode == 'cancel_before':
        model._clear_context_state.assert_not_called()
        model._lib.llama_batch_init.assert_not_called()
    else:
        assert model._clear_context_state.call_count == 2
        model._lib.llama_synchronize.assert_called_once_with(2)
        model._lib.llama_batch_free.assert_called_once_with(batch)


@pytest.mark.integration
def test_real_prefix_model_uses_full_prefill_for_each_chat_request():
    path = os.environ.get('LLAMA_TEST_PREFIX_MODEL', '').strip()
    if not path:
        pytest.skip('Set LLAMA_TEST_PREFIX_MODEL to check a real declared PrefixLM model')
    with Llama(path, n_ctx=512, n_batch=512, n_ubatch=512, n_threads=4, n_gpu_layers=0) as model:
        assert model.is_prefix_lm
        for prompt in ('Reply with exactly READY.', 'What is 7 plus 5?'):
            stats = []
            result = model.create_chat_completion([{'role': 'user', 'content': prompt}],
                max_tokens=16, temperature=0., stream=False, cache_key='prefix-fixture',
                on_stats=stats.append)
            assert result['choices'][0]['message']['content'].strip()
            assert stats[-1]['reused_tokens'] == 0
            assert stats[-1]['cache_status'] == 'prefix_lm_full_prefill'
            assert stats[-1]['completed'] is True
            assert model._lib.llama_get_causal_attn(model._ctx)
