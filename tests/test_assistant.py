"""Paired MTP lifetime and native call contracts without model weights."""
from concurrent.futures import CancelledError
from types import SimpleNamespace
from unittest.mock import Mock

import cffi
import pytest

from llama_cpp_py_sync import AssistantTarget, GemmaAssistant
from llama_cpp_py_sync.llama import Llama


def pair(tmp_path, *, target_arch='gemma4', head_arch='gemma4-assistant', width=2,
         context=11, samples=(7, 8, 31), owner_class=Llama):
    ffi = cffi.FFI()
    ffi.cdef('typedef int llama_pos; typedef bool (*ggml_abort_callback)(void *); '
             'struct llama_embd { const float * data; size_t n_rows; size_t n_embd; };')
    calls = []
    target_row = ffi.new('float[]', [0.25, 0.75])
    head_row = ffi.new('float[]', [0.5, 0.5])
    selected = iter(samples)
    memory = {'position': 3}

    def add_token(batch, seq, token):
        batch.tokens.append(token)
        return len(batch.tokens) - 1

    def clear(batch):
        batch.tokens.clear()
        batch.positions.clear()

    def set_position(batch, index, pos):
        calls.append(('position', pos[0]))
        while len(batch.positions) <= index:
            batch.positions.append(None)
        batch.positions[index] = pos[0]
        return True

    def process(ctx, kind, batch):
        result = lib.llama_process.return_value
        if result == 0 and ctx == 10:
            memory['position'] = max(batch.positions)
        return result

    def remove(mem, seq, start, end):
        result = lib.llama_memory_seq_rm.return_value
        if result:
            memory['position'] = start - 1
        return result

    def string(value, buf, size):
        raw = value.encode()
        if size:
            ffi.memmove(buf, raw + b'\x00', min(size, len(raw) + 1))
        return len(raw)

    lib = SimpleNamespace(
        llama_model_default_params=lambda: SimpleNamespace(n_gpu_layers=0),
        llama_model_load_from_file=Mock(return_value=2),
        llama_model_free=Mock(side_effect=lambda p: calls.append(('free_model', p))),
        llama_context_default_params=lambda: SimpleNamespace(),
        llama_init_from_model=Mock(return_value=ffi.NULL if context == 0 else context),
        llama_free=Mock(side_effect=lambda p: calls.append(('free_context', p))),
        llama_model_meta_count=lambda _: 1,
        llama_model_meta_key_by_index=lambda m, i, buf, size: string('general.architecture', buf, size),
        llama_model_meta_val_str_by_index=lambda m, i, buf, size: string(target_arch if m == 1 else head_arch, buf, size),
        llama_model_n_embd_out=lambda m: 2 if m == 1 else width,
        llama_get_ctx_other=lambda _: 10,
        llama_set_embeddings_nextn=Mock(),
        llama_get_embeddings_nextn_ith=Mock(side_effect=lambda ctx, idx: target_row if ctx == 10 else head_row),
        llama_batch_ext_init=Mock(side_effect=lambda _: SimpleNamespace(tokens=[], positions=[])),
        llama_batch_ext_free=Mock(), llama_batch_ext_clear=Mock(side_effect=clear),
        llama_batch_ext_add_token=Mock(side_effect=add_token),
        llama_batch_ext_set_embd_state=Mock(return_value=True),
        llama_batch_ext_set_pos=Mock(side_effect=set_position),
        llama_batch_ext_set_output_logits=lambda *_: True,
        llama_batch_ext_set_output_embd=lambda *_: True,
        llama_process=Mock(return_value=0, side_effect=process),
        llama_sampler_init_greedy=lambda: 12,
        llama_sampler_sample=Mock(side_effect=lambda *_: next(selected)),
        llama_sampler_free=Mock(),
        llama_get_memory=lambda _: 13,
        llama_memory_seq_pos_max=lambda *_: memory['position'],
        llama_memory_seq_rm=Mock(return_value=True, side_effect=remove),
        llama_memory_clear=Mock(side_effect=lambda *_: memory.update(position=-1)),
        llama_n_ctx=lambda _: 16, llama_n_batch=lambda _: 8, llama_n_ubatch=lambda _: 4,
        llama_vocab_n_tokens=lambda _: 32,
        llama_vocab_is_eog=lambda vocab, token: token == 31,
        llama_set_abort_callback=Mock(),
    )
    target = object.__new__(owner_class)
    target._model, target._ctx, target._vocab = 1, 10, 14
    target._lib, target._ffi, target._sampler = lib, ffi, None
    path = tmp_path / 'head.gguf'
    path.write_bytes(b'fixture')
    return target, path, lib, calls


def test_paired_context_is_owned_and_target_cannot_close_first(tmp_path):
    target, path, lib, calls = pair(tmp_path)
    head = GemmaAssistant(target, path, n_threads=2)
    params = lib.llama_init_from_model.call_args.args[1]
    assert (params.ctx_type, params.ctx_other, params.n_ctx, params.n_batch, params.n_ubatch) == (1, 10, 16, 8, 4)
    assert params.n_threads == params.n_threads_batch == 2
    with pytest.raises(RuntimeError, match='paired assistants'):
        target.close()
    assert calls == []
    head.close()
    head.close()
    assert calls == [('free_context', 11), ('free_model', 2)]
    target.close()
    assert calls[-2:] == [('free_context', 10), ('free_model', 1)]


def test_native_owner_protocol_does_not_require_llama_inheritance(tmp_path):
    methods = ('_register_assistant_head', '_unregister_assistant_head', '_model_metadata',
               '_record_evaluated_tokens', '_configure_generation_sampler', '_set_abort_callback',
               '_sample_token', '_eval_tokens', '_clear_context_state', 'tokenize', 'close', 'n_vocab')
    owner_class = type('NativeOwner', (), {name: getattr(Llama, name) for name in methods})
    target, path, lib, _ = pair(tmp_path, owner_class=owner_class, samples=(31,))
    assert not isinstance(target, Llama) and isinstance(target, AssistantTarget)
    with GemmaAssistant(target, path) as head:
        assert head.propose(6) == (31,)
        with pytest.raises(RuntimeError, match='paired assistants'):
            target.close()
    target.close()


def test_closed_target_is_rejected_before_native_metadata_or_vocab_queries(tmp_path):
    target, path, lib, _ = pair(tmp_path)
    target.close()
    lib.llama_vocab_n_tokens = Mock(side_effect=AssertionError('Closed vocabulary must not be read'))
    with pytest.raises(ValueError, match='live'):
        GemmaAssistant(target, path)
    lib.llama_vocab_n_tokens.assert_not_called()


@pytest.mark.parametrize('settings', [{'target_arch': 'llama'}, {'head_arch': 'llama'}, {'width': 3}, {'context': 0}])
def test_incompatible_or_failed_pair_releases_only_owned_resources(tmp_path, settings):
    target, path, lib, calls = pair(tmp_path, **settings)
    with pytest.raises((ValueError, RuntimeError)):
        GemmaAssistant(target, path)
    assert not target._assistant_heads
    assert ('free_context', 10) not in calls and ('free_model', 1) not in calls
    target.close()


def test_candidates_use_shared_position_and_do_not_decode_the_target(tmp_path):
    target, path, lib, calls = pair(tmp_path)
    with GemmaAssistant(target, path) as head:
        assert head.propose(6) == (7, 8, 31)
        assert [item for item in calls if item[0] == 'position'] == [('position', 4)] * 3
        assert [call.args[2] for call in lib.llama_batch_ext_add_token.call_args_list] == [6, 7, 8]
        assert all(call.args[0] == 11 for call in lib.llama_process.call_args_list)
        assert lib.llama_batch_ext_free.call_count == 1
        assert lib.llama_sampler_free.call_args.args == (12,)
    target.close()


@pytest.mark.parametrize('token,length', [(-1, 4), (32, 4), (True, 4), (6, 0), (6, True), (6, 4097)])
def test_invalid_candidate_input_never_decodes(tmp_path, token, length):
    target, path, lib, _ = pair(tmp_path)
    with GemmaAssistant(target, path) as head:
        with pytest.raises(ValueError):
            head.propose(token, n_draft=length)
        lib.llama_process.assert_not_called()
    target.close()


def test_cancellation_cleans_request_and_keeps_pair_reusable(tmp_path):
    target, path, lib, _ = pair(tmp_path, samples=(7, 31))
    with GemmaAssistant(target, path) as head:
        with pytest.raises(CancelledError):
            head.propose(6, cancel_callback=lambda: True)
        lib.llama_process.assert_not_called()
        assert lib.llama_set_abort_callback.call_args.args[1] == target._ffi.NULL
        assert head.propose(6) == (7, 31)
    target.close()


def test_busy_pair_cannot_be_closed_during_native_decode(tmp_path):
    target, path, lib, _ = pair(tmp_path, samples=(31,))
    with GemmaAssistant(target, path) as head:
        def decode(*_):
            with pytest.raises(RuntimeError, match='busy'):
                head.close()
            return 0
        lib.llama_process.side_effect = decode
        assert head.propose(6) == (31,)
    target.close()


def test_missing_or_nonfinite_hidden_state_does_not_decode(tmp_path):
    target, path, lib, _ = pair(tmp_path)
    with GemmaAssistant(target, path) as head:
        for row in (target._ffi.NULL, target._ffi.new('float[]', [float('nan'), 0])):
            lib.llama_get_embeddings_nextn_ith = lambda *_, row=row: row
            with pytest.raises(RuntimeError):
                head.propose(6)
        lib.llama_process.assert_not_called()
    target.close()


def test_end_token_and_full_context_do_not_allocate_draft_work(tmp_path):
    target, path, lib, _ = pair(tmp_path)
    with GemmaAssistant(target, path) as head:
        assert head.propose(31) == ()
        lib.llama_memory_seq_pos_max = lambda *_: 14
        assert head.propose(6) == ()
        lib.llama_batch_ext_init.assert_not_called()
    target.close()


def test_second_assistant_or_missing_api_cannot_disturb_the_first_pair(tmp_path):
    target, path, lib, _ = pair(tmp_path)
    with GemmaAssistant(target, path):
        with pytest.raises(RuntimeError, match='already'):
            GemmaAssistant(target, path)
    lib.llama_process = None
    with pytest.raises(NotImplementedError):
        GemmaAssistant(target, path)
    assert not target._assistant_heads
    target.close()


def test_native_failure_releases_request_and_preserves_target(tmp_path):
    target, path, lib, calls = pair(tmp_path, samples=(31,))
    with GemmaAssistant(target, path) as head:
        lib.llama_process.return_value = 1
        with pytest.raises(RuntimeError, match='decode failed'):
            head.propose(6)
        assert lib.llama_batch_ext_free.call_count == 1
        assert lib.llama_sampler_free.call_count == 1
        assert ('free_context', 10) not in calls
        lib.llama_process.return_value = 0
        assert head.propose(6) == (31,)
    target.close()


def test_all_gpu_layers_uses_the_existing_native_sentinel(tmp_path):
    target, path, lib, _ = pair(tmp_path)
    with GemmaAssistant(target, path, n_gpu_layers=-1):
        assert lib.llama_model_load_from_file.call_args.args[1].n_gpu_layers == 2**31 - 1
    target.close()


@pytest.mark.parametrize('samples,accepted,next_token,finished,trim', [
    ((7, 8, 9, 12), (6, 7, 8, 9), 12, False, None),
    ((12,), (6,), 12, False, 5),
    ((7, 13), (6, 7), 13, False, 6),
    ((7, 8, 14), (6, 7, 8), 14, False, 7),
    ((31,), (6,), None, True, 5),
])
def test_target_verifies_every_emitted_candidate_and_trims_rejected_kv(
        tmp_path, samples, accepted, next_token, finished, trim):
    target, path, lib, _ = pair(tmp_path, samples=samples)
    target._sampler = 42
    target._chat_cache_tokens, target._chat_cache_key = [1, 2, 3, 4], 'session'
    with GemmaAssistant(target, path) as head:
        result = head.verify_tokens(6, (7, 8, 9))
        assert result.accepted_tokens == accepted
        assert result.next_token == next_token and result.finished == finished
        assert result.proposed_tokens == 3
        assert target._chat_cache_tokens == [1, 2, 3, 4, *accepted]
        assert target._chat_cache_key == 'session'
        assert lib.llama_memory_seq_pos_max(13, 0) == 3 + len(accepted)
        if trim is None:
            lib.llama_memory_seq_rm.assert_not_called()
        else:
            assert lib.llama_memory_seq_rm.call_args.args == (13, 0, trim, -1)
        assert lib.llama_batch_ext_free.call_count == 1
        assert all(call.args[0] == 42 and call.args[1] == 10
                   for call in lib.llama_sampler_sample.call_args_list)
    target.close()


def test_rejected_prefix_continuation_uses_the_matching_target_hidden_row(tmp_path):
    target, path, lib, _ = pair(tmp_path, samples=(7, 12, 31))
    target._sampler = 42
    with GemmaAssistant(target, path) as head:
        result = head.verify_tokens(6, (7, 8, 9))
        assert result.accepted_tokens == (6, 7) and result.next_token == 12
        assert lib.llama_get_embeddings_nextn_ith.call_args.args == (10, 1)
        lib.llama_get_embeddings_nextn_ith.reset_mock()
        assert head.propose(result.next_token) == (31,)
        lib.llama_get_embeddings_nextn_ith.assert_not_called()
    target.close()


@pytest.mark.parametrize('decode_error,rollback_error', [(True, False), (False, True)])
def test_failed_target_verification_invalidates_native_and_tracked_state(tmp_path, decode_error, rollback_error):
    target, path, lib, _ = pair(tmp_path, samples=(12,))
    target._sampler = 42
    target._chat_cache_tokens, target._chat_cache_key = [1, 2, 3, 4], 'session'
    with GemmaAssistant(target, path) as head:
        lib.llama_process.return_value = 1 if decode_error else 0
        lib.llama_memory_seq_rm.return_value = not rollback_error
        with pytest.raises(RuntimeError):
            head.verify_tokens(6, (7, 8))
        assert target._chat_cache_tokens is None and target._chat_cache_key is None
        lib.llama_memory_clear.assert_called_once()
        assert lib.llama_batch_ext_free.call_count == 1
        assert lib.llama_memory_seq_pos_max(13, 0) == -1
        assert head._continuation_hidden is None
    target.close()


@pytest.mark.parametrize('candidates', [(True,), (-1,), (32,), (31, 7), '7', [7] * 4097])
def test_invalid_verification_candidates_never_mutate_target(tmp_path, candidates):
    target, path, lib, _ = pair(tmp_path)
    target._sampler = 42
    with GemmaAssistant(target, path) as head:
        with pytest.raises(ValueError):
            head.verify_tokens(6, candidates)
        lib.llama_process.assert_not_called()
        lib.llama_memory_clear.assert_not_called()
    target.close()


def test_target_eog_is_not_committed_as_a_candidate(tmp_path):
    target, path, lib, _ = pair(tmp_path, samples=(7, 31))
    target._sampler = 42
    with GemmaAssistant(target, path) as head:
        result = head.verify_tokens(6, (7, 31))
        assert result.accepted_tokens == (6, 7) and result.finished
        assert lib.llama_memory_seq_rm.call_args.args == (13, 0, 6, -1)
        assert head.verify_tokens(31, ()).accepted_tokens == ()
    target.close()


@pytest.mark.parametrize('stage', ['before', 'decode', 'sampling'])
def test_verification_cancellation_preserves_or_clears_state_at_the_correct_boundary(tmp_path, stage):
    target, path, lib, _ = pair(tmp_path)
    target._sampler = 42
    target._chat_cache_tokens, target._chat_cache_key = [1, 2, 3, 4], 'session'
    state = {'calls': 0, 'cancelled': stage == 'before'}
    def cancel():
        state['calls'] += 1
        return state['cancelled'] or (stage == 'sampling' and state['calls'] > 1)
    with GemmaAssistant(target, path) as head:
        if stage == 'decode':
            def abort_decode(*_):
                state['cancelled'] = True
                callback = lib.llama_set_abort_callback.call_args.args[1]
                assert callback(target._ffi.NULL)
                return 2
            lib.llama_process.side_effect = abort_decode
        with pytest.raises(CancelledError):
            head.verify_tokens(6, (7, 8), cancel_callback=cancel)
        if stage == 'before':
            assert target._chat_cache_tokens == [1, 2, 3, 4]
            lib.llama_memory_clear.assert_not_called()
            lib.llama_batch_ext_init.assert_not_called()
        else:
            assert target._chat_cache_tokens is None
            lib.llama_memory_clear.assert_called_once()
            assert lib.llama_set_abort_callback.call_args.args[1] == target._ffi.NULL
            assert lib.llama_batch_ext_free.call_count == 1
    target.close()


def generation_pair(tmp_path, samples, *, owner_class=Llama):
    target, path, lib, calls = pair(tmp_path, samples=samples, owner_class=owner_class)
    target._n_batch = 8
    target.tokenize = Mock(return_value=[1, 2, 3, 4])
    target._configure_generation_sampler = Mock(side_effect=lambda *_, **kw: setattr(target, '_sampler', 42))
    def batch(size, *_):
        return SimpleNamespace(n_tokens=size, token=[0] * size, pos=[0] * size,
                               n_seq_id=[0] * size, seq_id=[[0] for _ in range(size)], logits=[0] * size)
    def decode(ctx, item):
        lib.llama_memory_seq_rm(13, 0, max(item.pos[:item.n_tokens]) + 1, -1)
        return 0
    lib.llama_batch_init = batch
    lib.llama_batch_free = Mock()
    lib.llama_decode = Mock(side_effect=decode)
    return target, path, lib, calls


@pytest.mark.parametrize('samples,expected,accepted', [
    ((6, 7, 8, 7, 8, 9, 31), [6, 7, 8, 9], 2),
    ((6, 7, 8, 12, 9, 14, 31), [6, 12, 14], 0),
])
def test_verified_generation_emits_only_target_tokens(tmp_path, samples, expected, accepted):
    target, path, lib, _ = generation_pair(tmp_path, samples)
    with GemmaAssistant(target, path) as head:
        assert list(head.generate_tokens('rendered', max_tokens=len(expected), n_draft=2,
                                         temperature=0, seed=7)) == expected
        stats = head.last_generation_stats
        assert stats['status'] == 'completed'
        assert stats['accepted_drafts'] == accepted
        assert stats['target_verified_tokens'] == stats['delivered_tokens'] == len(expected)
        target.tokenize.assert_called_once_with('rendered', add_special=True, parse_special=True)
        assert lib.llama_memory_seq_pos_max(13, 0) == 3 + len(expected)
    target.close()


def test_verified_prefill_reports_completed_batches_and_keeps_penalty_settings(tmp_path):
    target, path, lib, _ = generation_pair(tmp_path, (31,))
    target.tokenize.return_value = list(range(12))
    progress = []
    with GemmaAssistant(target, path) as head:
        assert list(head.generate_tokens('rendered', max_tokens=1, frequency_penalty=.25,
            presence_penalty=-.5, on_progress=lambda done, total: progress.append((done, total)))) == []
        assert progress == [(0, 12), (8, 12), (12, 12)]
        assert target._configure_generation_sampler.call_args.kwargs == {
            'frequency_penalty': .25, 'presence_penalty': -.5}
        assert head.last_generation_stats['stop_reason'] == 'eog'
    target.close()


def test_progress_callback_failure_releases_generation_and_invalidates_target(tmp_path):
    target, path, lib, _ = generation_pair(tmp_path, ())
    def fail_progress(*_):
        raise RuntimeError('fixture progress failure')
    with GemmaAssistant(target, path) as head:
        with pytest.raises(RuntimeError, match='fixture progress failure'):
            list(head.generate_tokens('rendered', max_tokens=1, on_progress=fail_progress))
        assert head.last_generation_stats['status'] == 'error'
        assert head.last_generation_stats['stop_reason'] == 'decode_error'
        assert lib.llama_memory_seq_pos_max(13, 0) == -1
        assert not head._generation_active
    target.close()


def test_abandoned_generation_owns_lease_and_clears_undelivered_verified_state(tmp_path):
    target, path, lib, _ = generation_pair(tmp_path, (6, 7, 8, 7, 8, 9))
    with GemmaAssistant(target, path) as head:
        stream = head.generate_tokens('private prompt', max_tokens=4, n_draft=2)
        assert next(stream) == 6
        with pytest.raises(RuntimeError, match='iterator'):
            head.close()
        with pytest.raises(RuntimeError, match='active'):
            head.propose(9)
        with pytest.raises(RuntimeError, match='active'):
            head.verify_tokens(9, ())
        with pytest.raises(RuntimeError, match='active'):
            list(head.generate_tokens('another', max_tokens=1))
        stream.close()
        assert lib.llama_memory_seq_pos_max(13, 0) == -1
        assert head.last_generation_stats['status'] == 'abandoned'
        assert head.last_generation_stats['delivered_tokens'] == 1
        assert head.last_generation_stats['target_verified_tokens'] == 3
        stats = head.last_generation_stats
        stats['status'] = 'changed'
        assert head.last_generation_stats['status'] == 'abandoned'
        assert 'private' not in repr(head.last_generation_stats)
    target.close()


def test_cancelled_generation_can_start_a_new_target_request(tmp_path):
    target, path, lib, _ = generation_pair(tmp_path, (6, 7, 8, 7, 8, 9))
    state = {'cancelled': False}
    with GemmaAssistant(target, path) as head:
        stream = head.generate_tokens('first', max_tokens=4, n_draft=2,
                                      cancel_callback=lambda: state['cancelled'])
        assert next(stream) == 6
        state['cancelled'] = True
        with pytest.raises(CancelledError):
            next(stream)
        assert head.last_generation_stats['status'] == 'cancelled'
        assert lib.llama_memory_seq_pos_max(13, 0) == -1
        samples = iter((10, 31))
        lib.llama_sampler_sample.side_effect = lambda *_: next(samples)
        assert list(head.generate_tokens('next', max_tokens=1)) == [10]
        assert head.last_generation_stats['status'] == 'completed'
    target.close()


@pytest.mark.parametrize('code,status,error', [(2, 'cancelled', CancelledError), (1, 'error', RuntimeError)])
def test_prefill_abort_is_typed_and_never_hides_a_different_native_failure(tmp_path, code, status, error):
    target, path, lib, _ = generation_pair(tmp_path, ())
    state = {'cancelled': False}
    def abort(*_):
        state['cancelled'] = True
        return code
    lib.llama_decode.side_effect = abort
    with GemmaAssistant(target, path) as head:
        with pytest.raises(error):
            list(head.generate_tokens('input', max_tokens=1,
                                       cancel_callback=lambda: state['cancelled']))
        assert head.last_generation_stats['status'] == status
        assert lib.llama_set_abort_callback.call_args.args[1] == target._ffi.NULL
        assert lib.llama_memory_seq_pos_max(13, 0) == -1
    target.close()


@pytest.mark.parametrize('stage', ['draft', 'verify'])
@pytest.mark.parametrize('code', [-2, -1, 1, 2])
@pytest.mark.parametrize('cancelled', [False, True])
def test_native_request_failure_requires_abort_status_for_cancellation(tmp_path, stage, code, cancelled):
    from llama_cpp_py_sync.llama import NativeDecodeError

    target, path, lib, _ = pair(tmp_path)
    target._sampler = 42
    state = {'cancelled': False}

    def fail_decode(*_):
        state['cancelled'] = cancelled
        return code

    lib.llama_process.side_effect = fail_decode
    with GemmaAssistant(target, path) as head:
        action = head.propose if stage == 'draft' else lambda token, **kw: head.verify_tokens(token, (7,), **kw)
        error = CancelledError if code == 2 and cancelled else NativeDecodeError
        with pytest.raises(error) as failure:
            action(6, cancel_callback=lambda: state['cancelled'])
        if error is NativeDecodeError:
            assert failure.value.code == code
        assert lib.llama_batch_ext_free.call_count == 1
        assert lib.llama_set_abort_callback.call_args.args[1] == target._ffi.NULL
        assert lib.llama_memory_clear.call_count == int(stage == 'verify')
        # Cleanup also releases the operation lock after every native status.
        assert head._lock.acquire(blocking=False)
        head._lock.release()
    target.close()


@pytest.mark.parametrize('options', [{'temperature': float('nan')}, {'top_p': 2}, {'seed': True},
                                   {'n_draft': 0}, {'max_tokens': -1}, {'repeat_penalty': 0}])
def test_invalid_generation_settings_do_not_touch_target(tmp_path, options):
    target, path, lib, _ = generation_pair(tmp_path, ())
    with GemmaAssistant(target, path) as head:
        with pytest.raises(ValueError):
            head.generate_tokens('input', **options)
        lib.llama_memory_clear.assert_not_called()
        target._configure_generation_sampler.assert_not_called()
    target.close()


def test_zero_output_and_context_overflow_do_not_reset_previous_target_input(tmp_path):
    target, path, lib, _ = generation_pair(tmp_path, ())
    with GemmaAssistant(target, path) as head:
        assert list(head.generate_tokens('input', max_tokens=0)) == []
        assert head.last_generation_stats['status'] == 'completed'
        with pytest.raises(ValueError, match='context capacity'):
            list(head.generate_tokens('input', max_tokens=13))
        lib.llama_memory_clear.assert_not_called()
        assert lib.llama_memory_seq_pos_max(13, 0) == 3
    target.close()


def test_verified_generation_uses_the_existing_target_sampling_and_grammar_owner(tmp_path):
    target, path, lib, _ = generation_pair(tmp_path, (6, 31))
    with GemmaAssistant(target, path) as head:
        assert list(head.generate_tokens('input', max_tokens=1, temperature=0.3,
            top_k=17, top_p=0.8, min_p=0.1, repeat_penalty=1.2,
            repeat_last_n=32, seed=5, grammar='root ::= "x"')) == [6]
        assert target._configure_generation_sampler.call_args.args == (
            0.3, 17, 0.8, 0.1, 1.2, 32, 5, 'root ::= "x"', 'root')
    target.close()
