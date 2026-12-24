"""Upstream TTS text preparation and named voice binding contracts."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llama_cpp_py_sync._cffi_bindings import ffi
from llama_cpp_py_sync._tts import prepare_prompt
from llama_cpp_py_sync.llama import Llama


def fixture(template):
    strings = []
    def pointer(text):
        value = ffi.new('char[]', text.encode())
        strings.append(value)
        return value
    arrays = {'tokenizer.tts_dicts': ['gold'], 'tokenizer.tts_dict.gold.keys': ['hello'],
              'tokenizer.tts_dict.gold.values': [json.dumps('həˈloʊ')]}
    model = SimpleNamespace(_ffi=ffi, _model=object(), _vocab=object())
    model._lib = SimpleNamespace(llama_model_chat_template=lambda *_: pointer(template),
        llama_model_meta_arr_n=lambda _, key: len(arrays.get(key.decode(), [])),
        llama_model_meta_arr_str=lambda _, key, index: pointer(arrays[key.decode()][index]),
        llama_vocab_bos=lambda _: -1, llama_vocab_eos=lambda _: -1)
    context = SimpleNamespace(_ffi=ffi, _ctx=object(), _lib=SimpleNamespace(mtmd_gen_audio_g2p=lambda *_: 0))
    return model, context


def test_template_reads_nonnegative_special_tokens_from_the_vocabulary():
    model, context = fixture("{{ bos_token }}{{ messages[0].content }}{{ eos_token }}")
    tokens = [ffi.new("char[]", value) for value in (b"<s>", b"</s>")]
    model._lib.llama_vocab_bos = lambda _: 0
    model._lib.llama_vocab_eos = lambda _: 1
    model._lib.llama_vocab_get_text = lambda vocab, token: tokens[token]
    assert prepare_prompt(model, context, "Hello", "en-us", "af_heart") == "<s>Hello</s>"


def test_upstream_helper_matches_recorded_source_and_native_pin():
    root = Path(__file__).parents[1] / 'src/llama_cpp_py_sync'
    provenance = json.loads((root / 'tts_helper_provenance.json').read_text())
    assert hashlib.sha256((root / '_upstream_tts_norm.py').read_bytes()).hexdigest() == provenance['sha256']
    source = root.parents[1] / 'vendor/llama.cpp/scripts/chat_tts_norm.py'
    if source.is_file():
        original = source.read_bytes().replace(b'\r\n', b'\n')
        assert hashlib.sha256(original).hexdigest() == provenance['upstream_sha256']
    assert provenance['llama_cpp_commit'] == json.loads((root / 'native_manifest.json').read_text())['llama_cpp_commit']


def test_model_template_uses_upstream_dictionary_and_normalization_not_raw_text():
    model, context = fixture("{{ tts_dict('gold', tts_norm_sub(messages[0].content, '%u', '%0') | lower) }}")
    assert prepare_prompt(model, context, 'HELLO', 'en-us', 'af_heart') == 'həˈloʊ'
    first = model._tts_prompt_renderer
    assert prepare_prompt(model, context, 'hello', 'en-us', 'af_heart') == 'həˈloʊ'
    assert model._tts_prompt_renderer is first


def test_template_keeps_model_variables_and_local_list_operations():
    model, context = fixture("{% set ns=namespace(parts=[]) %}{% for i in range(2) %}"
        "{% set _=ns.parts.append(voice) %}{% endfor %}{{ language }}:{{ ns.parts | join(',') }}")
    assert prepare_prompt(model, context, 'hello', 'en-us', 'af_heart') == 'en-us:af_heart,af_heart'
    model, context = fixture('{% for i in range(100000000) %}x{% endfor %}')
    with pytest.raises(ValueError, match='iteration bound'):
        prepare_prompt(model, context, 'hello', None, None)


def test_named_voice_becomes_owned_native_speaker_bitmap_and_is_released():
    model, context = fixture('')
    voice = ffi.cast('mtmd_bitmap *', 1234)
    native = context._lib
    native.mtmd_gen_audio_get_info = Mock(return_value=SimpleNamespace(type=1, n_voices=2))
    native.mtmd_gen_audio_get_voice = Mock(return_value=voice)
    native.mtmd_helper_gen_audio_init = Mock(return_value=object())
    native.mtmd_helper_gen_audio_inp_default = Mock(return_value=ffi.new('struct mtmd_helper_gen_audio_inp *')[0])
    captured = []
    def capture(_, value):
        captured.append(value.speaker_ref)
        return 1
    native.mtmd_helper_gen_audio_set_input = Mock(side_effect=capture)
    native.mtmd_helper_gen_audio_free, native.mtmd_bitmap_free = Mock(), Mock()
    model._ctx = object()
    model._clear_context_state = model._configure_generation_sampler = model._set_abort_callback = Mock()
    model._get_multimodal_context = Mock(return_value=context)
    with pytest.raises(ValueError, match='rejected the requested options'):
        Llama.generate_audio(model, 'Hello', voice='af_heart')
    assert captured == [voice]
    native.mtmd_gen_audio_get_voice.assert_called_once_with(context._ctx, b'af_heart')
    native.mtmd_bitmap_free.assert_called_once_with(voice)


def test_named_voice_and_audio_reference_cannot_be_combined():
    with pytest.raises(ValueError, match='cannot be used together'):
        Llama.generate_audio(object(), 'Hello', voice='af_heart', speaker_reference=b'fixture')
