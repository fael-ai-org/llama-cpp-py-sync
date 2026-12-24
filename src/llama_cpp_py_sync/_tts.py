"""Render upstream model TTS templates with upstream's Python normalization."""
from __future__ import annotations

import json

_MAX_TEMPLATE = 1024 * 1024
_MAX_PROMPT = 256 * 1024


def _string(ffi, value, limit):
    if value == ffi.NULL:
        return ""
    raw = ffi.string(value, limit + 1)
    if len(raw) > limit:
        raise ValueError("Native TTS metadata exceeds its bound")
    return raw.decode("utf-8")


def prepare_prompt(model, context, text, language, voice):
    """Follow common_chat_get_tts_prompt using public metadata/audio APIs.

    The model supplies every language rule. Pattern semantics are the unchanged
    upstream Python reference, synchronized alongside the generated bindings.
    """
    lib, ffi = model._lib, model._ffi
    template = _string(ffi, lib.llama_model_chat_template(model._model, b"tts"), _MAX_TEMPLATE)
    if not template:
        return text
    if len(text) > 65536:
        raise ValueError("TTS input exceeds the template input bound")
    try:
        from jinja2.runtime import Namespace
        from jinja2.sandbox import SandboxedEnvironment
    except ImportError as exc:
        raise RuntimeError("Model TTS templates require the tts optional dependency") from exc
    from ._upstream_tts_norm import make_tts_dict, tts_norm_scan, tts_norm_sub

    cached = getattr(model, "_tts_prompt_renderer", None)
    if cached is None or cached[0] is not context:
        dictionaries = {}
        count = int(lib.llama_model_meta_arr_n(model._model, b"tokenizer.tts_dicts"))
        if count > 64:
            raise ValueError("Too many TTS dictionaries")
        entries, total_bytes = 0, 0
        for index in range(max(0, count)):
            name = _string(ffi, lib.llama_model_meta_arr_str(model._model, b"tokenizer.tts_dicts", index), 128)
            arrays = {}
            for field in ("keys", "values"):
                key = f"tokenizer.tts_dict.{name}.{field}".encode()
                size = int(lib.llama_model_meta_arr_n(model._model, key))
                entries += max(0, size)
                if size < 0 or entries > 2_000_000:
                    raise ValueError("Invalid or oversized TTS dictionary")
                values = []
                for row in range(size):
                    value = _string(ffi, lib.llama_model_meta_arr_str(model._model, key, row), 65536)
                    total_bytes += len(value.encode("utf-8"))
                    if total_bytes > 128 * 1024 * 1024:
                        raise ValueError("TTS dictionaries exceed their byte bound")
                    values.append(value)
                arrays[field] = values
            if len(arrays["keys"]) != len(arrays["values"]):
                raise ValueError("TTS dictionary keys and values differ")
            dictionaries[name] = arrays

        def g2p(word):
            if not isinstance(word, str) or len(word.encode("utf-8")) > 1024:
                raise ValueError("Invalid TTS pronunciation word")
            buffer = context._ffi.new("char[]", 4096)
            length = int(context._lib.mtmd_gen_audio_g2p(context._ctx, word.encode("utf-8"), buffer, 4096))
            if length >= 4096:
                raise ValueError("TTS pronunciation exceeds its bound")
            return "" if length <= 0 else context._ffi.string(buffer).decode("utf-8")

        def reject(message):
            raise ValueError(str(message))

        # Upstream templates append to their own temporary lists. The sandbox
        # receives only strings/JSON values and the closed helpers below.
        environment = SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        environment.globals.clear()
        environment.globals.update(namespace=Namespace, tts_norm_scan=tts_norm_scan,
            tts_norm_sub=tts_norm_sub, tts_dict=make_tts_dict(dictionaries), tts_g2p=g2p,
            raise_exception=reject)
        environment.filters["tojson"] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False)
        tokens = {}
        for name in ("bos", "eos"):
            token = int(getattr(lib, "llama_vocab_" + name)(model._vocab))
            tokens[name + "_token"] = "" if token < 0 else _string(
                ffi, lib.llama_vocab_get_text(model._vocab, token), 4096)
        cached = (context, environment.from_string(template), tokens)
        model._tts_prompt_renderer = cached
    remaining = 1_000_000
    def bounded_range(*args):
        nonlocal remaining
        if not 1 <= len(args) <= 3 or any(type(value) is not int for value in args):
            raise ValueError("Invalid TTS template range")
        result = range(*args)
        if len(result) > min(65536, remaining):
            raise ValueError("TTS template iteration bound exceeded")
        remaining -= len(result)
        return result
    cached[1].environment.globals["range"] = bounded_range
    rendered, size = [], 0
    for part in cached[1].generate(messages=[{"role": "user", "content": text}],
                                  language=language or "", voice=voice or "", **cached[2]):
        size += len(part)
        if size > _MAX_PROMPT:
            raise ValueError("TTS prompt exceeds its bound")
        rendered.append(part)
    return "".join(rendered)
