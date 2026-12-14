from types import SimpleNamespace
from unittest.mock import Mock

import cffi
import pytest

from llama_cpp_py_sync.llama import Llama


def label_context():
    ffi = cffi.FFI()
    lib = SimpleNamespace(llama_get_logits_ith=Mock(return_value=[0., .25, .75, -1.]))
    return SimpleNamespace(_ffi=ffi, _lib=lib, _ctx=2, _model=1, _embedding=False,
        n_ctx=64, n_vocab=4, tokenize=Mock(return_value=[0, 1]),
        _clear_context_state=Mock(), _eval_tokens=Mock())


def test_label_logits_preserve_requested_order_and_clear_context():
    model = label_context()
    assert Llama.score_labels(model, 'prompt', [2, 1]) == [.75, .25]
    model.tokenize.assert_called_once_with('prompt', add_special=False, parse_special=True)
    model._eval_tokens.assert_called_once_with([0, 1], 0)
    model._lib.llama_get_logits_ith.assert_called_once_with(2, -1)
    assert model._clear_context_state.call_count == 2


@pytest.mark.parametrize('labels', [[], [1], [1, 1], [1, -1], [1, 4], [True, 2], [[], 2]])
def test_invalid_label_ids_never_decode(labels):
    model = label_context()
    with pytest.raises(ValueError):
        Llama.score_labels(model, 'prompt', labels)
    model._eval_tokens.assert_not_called()


@pytest.mark.parametrize('mode', ['capacity', 'embedding', 'closed', 'null', 'nan', 'decode'])
def test_label_failures_do_not_return_stale_logits(mode):
    model = label_context()
    if mode == 'capacity':
        model.n_ctx = 1
    elif mode == 'embedding':
        model._embedding = True
    elif mode == 'closed':
        model._ctx = 0
    elif mode == 'null':
        model._lib.llama_get_logits_ith.return_value = model._ffi.NULL
    elif mode == 'nan':
        model._lib.llama_get_logits_ith.return_value = [0., float('nan'), .5]
    else:
        model._eval_tokens.side_effect = RuntimeError('decode failed')
    with pytest.raises((ValueError, RuntimeError)):
        Llama.score_labels(model, 'prompt', [1, 2])
    if mode in {'capacity', 'embedding', 'closed', 'decode'}:
        model._lib.llama_get_logits_ith.assert_not_called()


@pytest.mark.parametrize('mode', ['valid', 'capacity', 'no_tail', 'foreign', 'cancelled'])
def test_label_media_reuses_native_evaluator_and_bounds_context(mode):
    from contextlib import contextmanager

    from llama_cpp_py_sync.multimodal import MultimodalCancelledError

    model = label_context()
    chunks = [SimpleNamespace(type='image', n_pos=2, n_tokens=4),
              SimpleNamespace(type='text', n_pos=2, n_tokens=2)]
    if mode == 'capacity':
        model.n_ctx = 3
    if mode == 'no_tail':
        chunks.pop()
    @contextmanager
    def prepared(*args, **kwargs):
        yield chunks
    context = SimpleNamespace(model=object() if mode == 'foreign' else model,
                              tokenize_prompt=prepared, evaluate_prompt=Mock())
    kwargs = {'images': [b'fixture'], 'context': context, 'cancel_callback': lambda: mode == 'cancelled'}
    if mode == 'valid':
        assert Llama.score_labels(model, 'prompt', [1, 2], **kwargs) == [.25, .75]
        context.evaluate_prompt.assert_called_once_with(chunks, cancel_callback=kwargs['cancel_callback'])
    else:
        with pytest.raises((ValueError, MultimodalCancelledError)):
            Llama.score_labels(model, 'prompt', [1, 2], **kwargs)
        context.evaluate_prompt.assert_not_called()
    model._eval_tokens.assert_not_called()
