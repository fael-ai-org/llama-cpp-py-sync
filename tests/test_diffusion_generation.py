"""Masked refinement, capacity and cleanup contracts without model downloads."""
from concurrent.futures import CancelledError
from types import SimpleNamespace

import numpy as np
import pytest

from llama_cpp_py_sync._cffi_bindings import get_ffi
from llama_cpp_py_sync._diffusion import _sample, diffusion_capacity, generate_diffusion


def fixture_model(*, batch_width=8, shift=b"false", decode_result=0):
    ffi = get_ffi()
    state = {"batches": [], "clears": 0, "freed": 0, "callbacks": []}
    rows = [ffi.new("float[]", [0, 0, 0, -10]),
            ffi.new("float[]", [0, 8, 0, -10]),
            ffi.new("float[]", [0, 0, 3, -10])]

    def metadata(_model, _key, buffer, size):
        if shift is None:
            return -1
        ffi.memmove(buffer, shift + b"\0", len(shift) + 1)
        return len(shift)

    def allocate(n, _embeddings, _sequences):
        return SimpleNamespace(n_tokens=0, token=[0] * n, pos=[0] * n,
                               n_seq_id=[0] * n, seq_id=[[0] for _ in range(n)], logits=[0] * n)

    def decode(_ctx, batch):
        state["batches"].append((list(batch.token), list(batch.logits)))
        return decode_result

    def clear():
        state["clears"] += 1

    def free(_batch):
        state["freed"] += 1

    lib = SimpleNamespace(llama_model_is_diffusion=lambda _: True,
        llama_n_ctx=lambda _: 8, llama_n_batch=lambda _: batch_width,
        llama_n_ubatch=lambda _: batch_width, llama_vocab_n_tokens=lambda _: 4,
        llama_vocab_mask=lambda _: 3, llama_model_meta_val_str=metadata,
        llama_batch_init=allocate, llama_batch_free=free, llama_decode=decode,
        llama_set_causal_attn=lambda ctx, value: state.update(causal=value),
        llama_get_logits_ith=lambda ctx, index: rows[index], llama_vocab_is_eog=lambda *a: False)
    model = SimpleNamespace(_lib=lib, _ffi=ffi, _ctx=object(), _model=object(), _vocab=object(),
        tokenize=lambda *a, **kw: [0], _clear_context_state=clear,
        _set_abort_callback=lambda callback: state["callbacks"].append(callback),
        detokenize=lambda tokens, **kw: ''.join({1: 'A', 2: 'B'}[t] for t in tokens))
    model._diffusion_output_selection = (model._ctx, True)
    return model, state, rows


def test_refinement_uses_every_position_and_returns_only_the_stable_answer():
    model, state, _ = fixture_model()
    progress = []
    assert generate_diffusion(model, 'prompt', max_tokens=2, steps=2,
                              on_progress=lambda *args: progress.append(args)) == 'AB'
    assert state['batches'] == [([0, 3, 3], [0, 1, 1]), ([0, 1, 3], [0, 0, 1])]
    assert progress == [(1, 2), (2, 2)]
    assert state['causal'] is False and state['freed'] == 1
    assert state['callbacks'][-1] is None and state['clears'] >= 3


def test_full_batch_and_logits_budget_reject_before_native_allocation():
    model, state, _ = fixture_model(batch_width=2)
    with pytest.raises(ValueError, match='batch widths'):
        generate_diffusion(model, 'prompt', max_tokens=2)
    assert state['batches'] == [] and state['freed'] == 0
    model, state, _ = fixture_model()
    with pytest.raises(ValueError, match='memory budget'):
        generate_diffusion(model, 'prompt', max_tokens=2, max_logits_bytes=1)
    assert state['batches'] == [] and state['freed'] == 0
    # Keep the conservative full-sequence bound even when selecting logits:
    # older encoders can override sparse flags and allocate all positions.
    model, state, _ = fixture_model(batch_width=64)
    model._diffusion_output_selection = (model._ctx, False)
    model._lib.llama_n_ctx = lambda _: 64
    model.tokenize = lambda *args, **kwargs: [0] * 20
    with pytest.raises(ValueError, match='memory budget'):
        generate_diffusion(model, 'long prompt', max_tokens=2, max_logits_bytes=32)
    assert state['batches'] == [] and state['freed'] == 0


def test_verified_selection_admits_long_prompt_without_counting_it_as_output():
    model, state, rows = fixture_model(batch_width=64)
    model._lib.llama_n_ctx = lambda _: 64
    model.tokenize = lambda *args, **kwargs: [0] * 20
    model._lib.llama_get_logits_ith = lambda ctx, index: rows[index - 19]
    assert generate_diffusion(model, 'long prompt', max_tokens=2, max_logits_bytes=32) == 'AB'
    assert len(state['batches'][0][0]) == 22
    assert sum(state['batches'][0][1]) == 2


def test_blockwise_refinement_keeps_future_masks_and_freezes_completed_prefix():
    model, state, rows = fixture_model()
    rows.extend([rows[1], rows[2]])
    progress = []
    assert generate_diffusion(model, 'prompt', max_tokens=4, steps=4, block_length=2,
        on_progress=lambda *args: progress.append(args)) == 'ABAB'
    assert state['batches'] == [
        ([0, 3, 3, 3, 3], [0, 1, 1, 0, 0]),
        ([0, 1, 3, 3, 3], [0, 0, 1, 0, 0]),
        ([0, 1, 2, 3, 3], [0, 0, 0, 1, 1]),
        ([0, 1, 2, 1, 3], [0, 0, 0, 0, 1]),
    ]
    assert progress == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert state['freed'] == 1 and state['callbacks'][-1] is None


@pytest.mark.parametrize('block_length', [0, -1, True, 1.5, 0x80000000])
def test_blockwise_refinement_rejects_invalid_width_before_allocating(block_length):
    model, state, _ = fixture_model()
    with pytest.raises(ValueError, match='block_length'):
        generate_diffusion(model, 'prompt', max_tokens=4, block_length=block_length)
    assert state['freed'] == 0 and not state['batches']


def test_blockwise_refinement_requires_a_step_for_every_block():
    model, state, _ = fixture_model()
    with pytest.raises(ValueError, match='every output block'):
        generate_diffusion(model, 'prompt', max_tokens=4, steps=1, block_length=2)
    assert state['freed'] == 0 and not state['batches']


def test_blockwise_refinement_handles_the_partial_final_block():
    model, state, rows = fixture_model()
    rows.append(rows[1])
    assert generate_diffusion(model, 'prompt', max_tokens=3, steps=3, block_length=2) == 'ABA'
    assert len(state['batches']) == 3
    assert state['batches'][-1] == ([0, 1, 2, 3], [0, 0, 0, 1])


def test_blockwise_end_token_leaves_later_masks_unallocated_as_output():
    model, state, _ = fixture_model()
    model._lib.llama_vocab_is_eog = lambda _, token: token == 2
    result = generate_diffusion(model, 'prompt', max_tokens=4, steps=4,
                                block_length=2, return_details=True)
    assert result == dict(text='A', input_tokens=1, output_tokens=1, stop_reason='eog')
    assert len(state['batches']) == 2 and state['freed'] == 1


@pytest.mark.parametrize('selected', [False, True])
def test_capacity_measures_physical_rows_and_caches_only_the_live_context(selected):
    model, state, _ = fixture_model()
    model._diffusion_output_selection = None
    memory = model._ffi.new('float[]', 8)
    model._lib.llama_get_logits = lambda ctx: memory
    model._lib.llama_get_logits_ith = lambda ctx, index: memory + (0 if selected else 4)
    expected = dict(max_sequence_tokens=8, logit_rows=2, selected_outputs=selected)
    assert diffusion_capacity(model, max_logits_bytes=32) == expected
    assert state['batches'] == [([3, 3], [0, 1])]
    assert state['freed'] == 1 and state['callbacks'][-1] is None
    assert diffusion_capacity(model, max_logits_bytes=32) == expected
    assert len(state['batches']) == 1
    model._ctx = object()
    assert diffusion_capacity(model, max_logits_bytes=32) == expected
    assert len(state['batches']) == 2


def test_capacity_does_not_probe_outside_its_conservative_budget():
    model, state, _ = fixture_model()
    model._diffusion_output_selection = None
    assert diffusion_capacity(model, max_logits_bytes=16)['selected_outputs'] is False
    assert state['batches'] == []


def test_capacity_probe_failure_preserves_cleanup_without_caching_success():
    model, state, _ = fixture_model(decode_result=-1)
    model._diffusion_output_selection = None
    with pytest.raises(RuntimeError, match='capacity evaluation'):
        diffusion_capacity(model)
    assert model._diffusion_output_selection is None
    assert state['freed'] == 1 and state['callbacks'][-1] is None


def test_capacity_probe_cancellation_cleans_up_before_returning():
    model, state, _ = fixture_model()
    model._diffusion_output_selection = None
    calls = iter((False, True))
    with pytest.raises(CancelledError):
        diffusion_capacity(model, cancel_callback=lambda: next(calls))
    assert model._diffusion_output_selection is None
    assert state['freed'] == 1 and state['callbacks'][-1] is None


@pytest.mark.parametrize('mode', ['cancel', 'decode_error', 'callback_error'])
def test_failed_refinement_cleans_up_and_does_not_return_partial_text(mode):
    model, state, _ = fixture_model(decode_result=-1 if mode == 'decode_error' else 0)

    def progress(*_):
        raise RuntimeError('callback failed')

    with pytest.raises(CancelledError if mode == 'cancel' else RuntimeError):
        generate_diffusion(model, 'prompt', max_tokens=2,
            cancel_callback=(lambda: True) if mode == 'cancel' else None,
            on_progress=progress if mode == 'callback_error' else None)
    if mode == 'cancel':
        assert state['freed'] == 0 and state['callbacks'] == []
    else:
        assert state['freed'] == 1 and state['callbacks'][-1] is None


def test_native_shift_metadata_controls_the_logits_position():
    model, state, rows = fixture_model(shift=b'true')
    rows[0][1], rows[1][1], rows[1][2] = 8, 0, 3
    assert generate_diffusion(model, 'prompt', max_tokens=2) == 'AB'
    assert state['batches'][0][1] == [1, 1, 0]
    assert state['freed'] == 1


def test_embedding_context_retains_all_native_outputs():
    model, state, _ = fixture_model()
    model._embedding = True
    assert generate_diffusion(model, 'prompt', max_tokens=2) == 'AB'
    assert all(flags == [1, 1, 1] for _, flags in state['batches'])


def test_public_details_count_final_tokens_once_across_refinement_steps():
    from llama_cpp_py_sync.llama import Llama
    model, _, rows = fixture_model()
    details = Llama.generate_diffusion(model, 'prompt', max_tokens=2,
        stop_sequences=['B'], return_details=True)
    assert details == dict(text='A', input_tokens=1, output_tokens=2, stop_reason='stop_sequence')
    model._lib.llama_vocab_is_eog = lambda _, token: token == 2
    assert Llama.generate_diffusion(model, 'prompt', max_tokens=2, return_details=True) == dict(
        text='A', input_tokens=1, output_tokens=1, stop_reason='eog')


def test_unresolved_masks_are_never_exposed_as_generated_text():
    model, state, rows = fixture_model()
    rows[1][3] = rows[2][3] = 100
    with pytest.raises(RuntimeError, match='unresolved mask'):
        generate_diffusion(model, 'prompt', max_tokens=2)
    assert state['freed'] == 1


def test_end_token_terminates_the_answer_without_exposing_unused_mask_padding():
    model, state, rows = fixture_model()
    rows[1][1], rows[1][2], rows[2][3] = 0, 100, 8
    model._lib.llama_vocab_is_eog = lambda vocab, token: token == 2
    assert generate_diffusion(model, 'prompt', max_tokens=2) == ''
    assert len(state['batches']) == 1
    assert state['freed'] == 1


def test_end_token_after_a_gap_waits_for_earlier_tokens():
    model, state, rows = fixture_model()
    rows[2][2] = 100
    model._lib.llama_vocab_is_eog = lambda vocab, token: token == 2
    assert generate_diffusion(model, 'prompt', max_tokens=2) == 'A'
    assert len(state['batches']) == 2


def test_sampling_preserves_greedy_and_filtered_seeded_contracts():
    logits = np.array([0., 3., 1.])
    assert _sample(logits, 0, 0, 1, None)[0] == 1
    rng = np.random.Generator(np.random.MT19937(42))
    assert _sample(logits, .8, 1, 1, rng) == (1, 1.)
    with pytest.raises(RuntimeError, match='probability distribution'):
        _sample(np.array([float('nan')]), 0, 0, 1, rng)


@pytest.mark.integration
def test_real_diffusion_model_when_explicitly_provided(monkeypatch):
    import os
    from pathlib import Path
    from llama_cpp_py_sync.llama import Llama

    value = os.environ.get('LLAMA_TEST_DIFFUSION_MODEL', '').strip()
    if not value:
        pytest.skip('Set LLAMA_TEST_DIFFUSION_MODEL for native diffusion verification')
    path = Path(value)
    assert path.is_file()
    library = os.environ.get('LLAMA_TEST_DIFFUSION_LIBRARY', '').strip()
    if library:
        from llama_cpp_py_sync import _cffi_bindings
        assert _cffi_bindings._lib is None, 'Explicit native selection requires a fresh test process'
        target = str(Path(library).resolve(strict=True))
        monkeypatch.setattr(_cffi_bindings, '_find_library', lambda: target)
        print('Diffusion native library: ' + target, flush=True)
    context = int(os.environ.get('LLAMA_TEST_DIFFUSION_CONTEXT', '512'))
    with Llama(str(path), n_ctx=context, n_batch=context, n_ubatch=context,
               n_gpu_layers=int(os.environ.get('LLAMA_TEST_GPU_LAYERS', '0'))) as model:
        _verify_native_output_selection(model)
        result = model.generate_diffusion('One plus one is two. Two plus two is', max_tokens=16)
        # Full-output reference uses the same model, prompt and sampler. The
        # physical row test above ensures native code honors selection too.
        native_decode = model._lib.llama_decode

        class DenseReference:
            def __getattr__(self, name):
                return getattr(original, name)

            def llama_decode(self, context, batch):
                for i in range(batch.n_tokens):
                    batch.logits[i] = 1
                return native_decode(context, batch)

        original = model._lib
        model._lib = DenseReference()
        try:
            reference = model.generate_diffusion('One plus one is two. Two plus two is', max_tokens=16)
        finally:
            model._lib = original
        assert reference == result
        print('Diffusion native selected/full generation: identical', flush=True)
        if context >= 2048:
            capacity = model.get_diffusion_capacity()
            assert capacity['selected_outputs'] is True
            prompt = 'One plus one is two. ' * 180 + 'Two plus two is'
            inputs = len(model.tokenize(prompt, add_special=True, parse_special=True))
            assert capacity['logit_rows'] < inputs < context - 4
            details = model.generate_diffusion(prompt, max_tokens=4, steps=2, return_details=True)
            assert details['input_tokens'] == inputs and 0 <= details['output_tokens'] <= 4
            print(f'Diffusion native long prompt: inputs={inputs}, '
                  f'budget_rows={capacity["logit_rows"]}, output_tokens={details["output_tokens"]}', flush=True)
    assert isinstance(result, str) and result.strip()


def _verify_native_output_selection(model):
    """Measure physical native rows, not merely the requested batch flags."""
    lib, ffi = model._lib, model._ffi
    tokens = model.tokenize('One plus one is two.', add_special=True, parse_special=True)
    tokens += [int(lib.llama_vocab_mask(model._vocab))] * 4
    selected = [len(tokens) - 4, len(tokens) - 2]
    vocabulary = int(lib.llama_vocab_n_tokens(model._vocab))
    batch = lib.llama_batch_init(len(tokens), 0, 1)
    captured = []
    try:
        for embeddings in (True, False):
            model._clear_context_state()
            lib.llama_set_embeddings(model._ctx, embeddings)
            lib.llama_set_causal_attn(model._ctx, False)
            batch.n_tokens = len(tokens)
            for i, token in enumerate(tokens):
                batch.token[i], batch.pos[i], batch.n_seq_id[i] = token, i, 1
                batch.seq_id[i][0], batch.logits[i] = 0, int(i in selected)
            assert lib.llama_decode(model._ctx, batch) == 0
            base = lib.llama_get_logits(model._ctx)
            last = lib.llama_get_logits_ith(model._ctx, -1)
            assert base != ffi.NULL and last != ffi.NULL
            row_count = (last - base) // vocabulary + 1
            expected = len(tokens) if embeddings else len(selected)
            assert row_count == expected
            print(f'Diffusion native rows: embeddings={embeddings}, actual={row_count}, expected={expected}',
                  flush=True)
            captured.append([np.frombuffer(ffi.buffer(lib.llama_get_logits_ith(model._ctx, i),
                vocabulary * ffi.sizeof('float')), dtype=np.float32).copy() for i in selected])
        np.testing.assert_allclose(captured[0], captured[1], rtol=1e-4, atol=1e-4)
    finally:
        lib.llama_set_embeddings(model._ctx, bool(model._embedding))
        model._clear_context_state()
        lib.llama_batch_free(batch)
