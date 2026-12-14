"""Native chat formatting must never read beyond its allocated output buffer."""
from types import SimpleNamespace

import pytest

from llama_cpp_py_sync._cffi_bindings import ffi
from llama_cpp_py_sync.llama import Llama


class BoundedFFI:
    NULL = ffi.NULL
    new = staticmethod(ffi.new)

    @staticmethod
    def string(buffer, length):
        assert 0 <= length < ffi.sizeof(buffer), "Read exceeds allocated native output"
        return ffi.string(buffer, length)


def formatter(callback):
    model = object.__new__(Llama)
    model._ctx = model._model = model._sampler = None
    model._ffi = BoundedFFI()
    template = ffi.new("char[]", b"chatml")
    model._lib = SimpleNamespace(
        llama_model_chat_template=lambda *_: template,
        llama_chat_apply_template=callback,
    )
    return model


@pytest.mark.parametrize("length", [256, 257, 1024])
def test_positive_required_size_is_retried_before_reading(length):
    payload = ("x" * length).encode()
    capacities = []

    def apply(template, messages, count, assistant, output, capacity):
        capacities.append(capacity)
        if len(payload) < capacity:
            ffi.buffer(output, len(payload) + 1)[:] = payload + b"\0"
        return len(payload)

    prompt, images = formatter(apply)._format_chat_prompt([{"role": "user", "content": ""}])
    assert prompt == payload.decode() and images == []
    assert capacities == [256, length + 1]


def test_buffer_size_and_output_use_utf8_bytes():
    payload = ("世界" * 100).encode()
    capacities = []

    def apply(template, messages, count, assistant, output, capacity):
        capacities.append(capacity)
        if len(payload) < capacity:
            ffi.buffer(output, len(payload) + 1)[:] = payload + b"\0"
        return len(payload)

    prompt, _ = formatter(apply)._format_chat_prompt([{"role": "user", "content": "小"}])
    assert prompt == payload.decode()
    assert capacities == [262, len(payload) + 1]


def test_unsupported_template_keeps_role_fallback_without_size_retry():
    calls = []

    def apply(*args):
        calls.append(args[-1])
        return -1

    prompt, images = formatter(apply)._format_chat_prompt([
        {"role": "user", "content": "Keep the input"},
        {"role": "assistant", "content": "Previous answer"},
    ])
    assert prompt == "user: Keep the input\nassistant: Previous answer\nassistant:"
    assert images == [] and len(calls) == 1


def test_inconsistent_second_size_is_rejected_without_reading():
    capacities = []

    def apply(*args):
        capacities.append(args[-1])
        return 300 if len(capacities) == 1 else 1000

    with pytest.raises(RuntimeError, match="changed during buffer allocation"):
        formatter(apply)._format_chat_prompt([{"role": "user", "content": ""}])
    assert capacities == [256, 301]


def test_required_size_cannot_overflow_the_native_length_argument():
    with pytest.raises(ValueError, match="native buffer limit"):
        formatter(lambda *_: 2**31 - 1)._format_chat_prompt([{"role": "user", "content": ""}])
