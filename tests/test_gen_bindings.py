"""Header preprocessing must preserve the generated public function ABI."""

import pytest
from cffi import FFI

from scripts.gen_bindings import generate_cdef
from scripts.validate_cffi_surface import (
    _extract_cdef_function_signatures,
    _extract_header_function_signatures,
)


@pytest.mark.parametrize("directive", [
    "#define LLAMA_DRY_MAX_SEQ_BREAKERS 64",
    "  #define LLAMA_DRY_MAX_SEQ_BREAKERS (32 + 32)",
    "#define LLAMA_DRY_MAX_SEQ_BREAKERS \\\n    (32 + 32)",
    "#define LLAMA_DRY_MAX_SEQ_BREAKERS (32 + \\\r\n    32)",
])
def test_numeric_macro_does_not_change_following_sampler_signature(tmp_path, directive):
    # b12039 introduced this numeric define immediately before the DRY API.
    header = """
    LLAMA_API void llama_before(void);
    """ + directive + """
    LLAMA_API struct llama_sampler * llama_sampler_init_dry(
        const struct llama_vocab * vocab,
        float dry_multiplier, float dry_base, int32_t dry_allowed_length,
        int32_t dry_penalty_last_n, // last n tokens (0 = disable penalty)
        const char ** seq_breakers, size_t num_breakers);
    LLAMA_API void llama_after(void);
    #define TRAILING_VALUE 7"""
    path = tmp_path / "llama.h"
    path.write_bytes(header.encode("utf-8"))

    cdef = generate_cdef({"llama.h": path})

    assert "#" not in cdef
    signatures = _extract_cdef_function_signatures(cdef)
    assert signatures == _extract_header_function_signatures(header)
    assert set(signatures) == {"llama_before", "llama_sampler_init_dry", "llama_after"}
    ffi = FFI()
    ffi.cdef(cdef)


def test_enum_macro_aliases_and_bit_flags_keep_native_integer_values(tmp_path):
    header = tmp_path / 'llama.h'
    ggml = tmp_path / 'ggml.h'
    ggml.write_text('#define GGML_ROPE_TYPE_NEOX 2\n#define GGML_ROPE_TYPE_MROPE 8\n'
                    '#define GGML_ROPE_TYPE_IMROPE 40 // native layout\n'
                    '#define UNUSED_ALIGNMENT 16\n#define UNUSED_ALIGNMENT 32\n', encoding='utf-8')
    header.write_text('''enum llama_rope_type {
        NONE = -1,
        NORM = 0,
        NEOX = GGML_ROPE_TYPE_NEOX,
        MROPE = GGML_ROPE_TYPE_MROPE,
        IMROPE = GGML_ROPE_TYPE_IMROPE,
    };
    enum token_flags {
        A = 1 << 0,
        B = 1 << 8,
        ALIAS = B,
    };''', encoding='utf-8')
    ffi = FFI()
    ffi.cdef(generate_cdef({'llama.h': header, 'ggml.h': ggml}))
    assert tuple(ffi.sizeof(f'char[{name}]') for name in ('NEOX', 'MROPE', 'IMROPE')) == (2, 8, 40)
    assert tuple(ffi.sizeof(f'char[{name}]') for name in ('A', 'B', 'ALIAS')) == (1, 256, 256)


def test_unresolved_enum_macro_is_not_replaced_by_a_guessed_ordinal(tmp_path):
    header = tmp_path / 'llama.h'
    header.write_text('enum broken { FIRST=0, SECOND=UNRESOLVED_MACRO };', encoding='utf-8')
    with pytest.raises(ValueError, match='UNRESOLVED_MACRO'):
        FFI().cdef(generate_cdef({'llama.h': header}))


def test_generated_pinned_rope_and_token_flag_values():
    from llama_cpp_py_sync._cffi_bindings import ffi

    for name, value in {'LLAMA_ROPE_TYPE_NEOX': 2, 'LLAMA_ROPE_TYPE_MROPE': 8,
                        'LLAMA_ROPE_TYPE_IMROPE': 40, 'LLAMA_ROPE_TYPE_VISION': 24,
                        'LLAMA_TOKEN_ATTR_CONTROL': 8, 'LLAMA_TOKEN_ATTR_SINGLE_WORD': 512,
                        'LLAMA_ROPE_SCALING_TYPE_MAX_VALUE': 3}.items():
        assert ffi.sizeof(f'char[{name}]') == value
