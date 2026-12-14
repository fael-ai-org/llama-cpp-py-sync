"""Model lifecycle and sync validation without removed upstream aliases."""
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llama_cpp_py_sync.llama import Llama

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_load_mode_respects_matched_native_struct(mode):
    from cffi import FFI

    ffi = FFI()
    ffi.cdef("struct modern { int load_mode; }; struct legacy { bool use_mmap; bool use_mlock; bool use_direct_io; };")
    modern = ffi.new("struct modern *")
    legacy = ffi.new("struct legacy *")
    Llama._configure_model_loading(modern, mode)
    Llama._configure_model_loading(legacy, mode)
    assert modern.load_mode == mode
    assert legacy.use_mmap == (mode in (1, 2))
    assert legacy.use_mlock == (mode == 2)
    assert legacy.use_direct_io == (mode == 3)


@pytest.mark.parametrize("mode", [3, 99])
def test_unsupported_legacy_load_modes_fail_before_mutation(mode):
    from cffi import FFI

    ffi = FFI()
    ffi.cdef("struct legacy { bool use_mmap; bool use_mlock; };")
    params = ffi.new("struct legacy *", {"use_mmap": True, "use_mlock": True})
    with pytest.raises(ValueError):
        Llama._configure_model_loading(params, mode)
    assert params.use_mmap and params.use_mlock


@pytest.mark.parametrize('frequency,presence', [(0.0, 0.0), (.25, -.5)])
def test_generation_sampler_preserves_frequency_and_presence_penalties(frequency, presence):
    lib = Mock()
    owner = SimpleNamespace(_sampler=None, _lib=lib, n_vocab=32)
    Llama._configure_generation_sampler(owner, .8, 40, .95, .05, 1.1, 64, 7,
        frequency_penalty=frequency, presence_penalty=presence)
    lib.llama_sampler_init_penalties.assert_called_once_with(32, 64, 1.1, frequency, presence)


@pytest.mark.parametrize(('property_name', 'symbol', 'value'), [
    ('n_embd', 'llama_model_n_embd', 4096),
    ('n_layer', 'llama_model_n_layer', 32),
])
def test_model_dimensions_use_current_api_without_legacy_aliases(property_name, symbol, value):
    model = object.__new__(Llama)
    pointer = object()
    model._model = pointer
    calls = []
    def query(actual):
        calls.append(actual)
        return value
    model._lib = SimpleNamespace(**{symbol: query})
    try:
        assert getattr(model, property_name) == value
        assert calls == [pointer]
    finally:
        model._model = None


def test_close_releases_context_then_model_with_current_api_once():
    model = object.__new__(Llama)
    context, pointer = object(), object()
    model._ctx, model._model = context, pointer
    calls = []
    model._lib = SimpleNamespace(
        llama_free=lambda p: calls.append(('context', p)),
        llama_model_free=lambda p: calls.append(('model', p)),
    )
    model.close()
    model.close()
    assert calls == [('context', context), ('model', pointer)]
    assert model._ctx is None and model._model is None


def test_delegated_eval_records_cache_without_requiring_llama_inheritance():
    def batch(size, *_):
        return SimpleNamespace(n_tokens=size, token=[0] * size, pos=[0] * size,
                               n_seq_id=[0] * size, seq_id=[[0] for _ in range(size)], logits=[0] * size)
    owner = SimpleNamespace(_n_batch=2, _ctx=object(), _chat_cache_tokens=[1, 2],
                            _chat_cache_key='session', _lib=SimpleNamespace(
                                llama_batch_init=batch, llama_decode=lambda *_: 0,
                                llama_batch_free=lambda *_: None))
    assert Llama._eval_tokens(owner, [3, 4, 5], 2) == 5
    assert owner._chat_cache_tokens == [1, 2, 3, 4, 5]
    assert owner._chat_cache_key == 'session'


def test_sync_validator_accepts_bindings_without_removed_model_aliases(tmp_path):
    source = (ROOT / 'src/llama_cpp_py_sync/_cffi_bindings.py').read_text(encoding='utf-8')
    for symbol in ('llama_free_model', 'llama_load_model_from_file', 'llama_n_embd',
                   'llama_n_layer', 'llama_new_context_with_model'):
        source = re.sub(r'(?m)^[^\n;{}]*\b' + symbol + r'\s*\([^;{}]*\);', '', source)
        assert not re.search(r'\b' + symbol + r'\s*\(', source)
    bindings = tmp_path / '_cffi_bindings.py'
    bindings.write_text(source, encoding='utf-8')
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/validate_high_level_api.py'),
                             '--bindings', str(bindings)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
