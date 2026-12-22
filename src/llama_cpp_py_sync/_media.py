"""Bounded descriptive media generation through existing public MTMD APIs."""
from __future__ import annotations

from typing import Any, Callable, Iterator


def describe_media(model, media: Any, *, modality: str, prompt: str | None = None,
                   projector_path=None, discover_projector: bool = True,
                   max_tokens: int = 256, temperature: float = 0.0,
                   top_k: int = 40, top_p: float = 0.95, seed: int | None = None,
                   stream: bool = False, cancel_callback: Callable[[], bool] | None = None,
                   projector_use_gpu: bool = True, projector_device=None,
                   fps: float = 1.0, ffmpeg_bin_dir=None) -> str | Iterator[str]:
    """Describe input without transcription cleanup or invented task support.

    Video timestamps belong to the supplied clip; applications that crop must
    retain the source offset. Video soundtrack analysis is explicitly excluded.
    A streaming caller must close the iterator when abandoning a request.
    ``model.last_media_info`` reports input provenance, ``finish_reason``
    (stop/length/cancelled/error), ``output_tokens`` (sampled, excluding EOG)
    and ``complete`` (true only for a normal stop). It never asserts quality.
    """
    from .multimodal import MultimodalCancelledError, _check_cancelled

    if modality not in {"audio", "video"}:
        raise ValueError("modality must be audio or video")
    if prompt is not None and (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000):
        raise ValueError("prompt must be a nonempty bounded string")
    if type(max_tokens) is not int or not 0 < max_tokens < model._n_ctx:
        raise ValueError("max_tokens must fit within the model context")
    if type(stream) is not bool:
        raise ValueError("stream must be a boolean")
    request = prompt or (
        "Describe the audible speech and other sounds in chronological order. "
        "Distinguish what you hear from uncertainty." if modality == "audio" else
        "Describe the visible objects, actions and changes in chronological order. "
        "Use the supplied timestamps and state uncertainty. Audio was not analyzed.")

    def generate():
        stats = model.last_media_info = {"modality": modality, "finish_reason": None,
                                        "output_tokens": 0, "complete": False}
        try:
            _check_cancelled(cancel_callback)
            model._clear_context_state()
            model._configure_generation_sampler(temperature, top_k, top_p, 0.0, 1.0, 0, seed)
            model._set_abort_callback(cancel_callback)
            context = model._get_multimodal_context(projector_path,
                discover_projector=discover_projector, use_gpu=projector_use_gpu,
                device=projector_device, cancel_callback=cancel_callback)
            if context.marker in request:
                raise ValueError("Description text cannot contain reserved media markers")
            formatted, _ = model._format_chat_prompt(
                [{"role": "user", "content": request + "\n" + context.marker}], None)
            if modality == "audio":
                raw, info = context._timed_media_input(media, "audio", context._mtmd_helper_init_opt())
                tokenized = context.tokenize_audio_prompt(formatted, raw, cancel_callback=cancel_callback)
                tokenized.media_info = info
            else:
                tokenized = context.tokenize_video_prompt(formatted, media, fps=fps,
                    ffmpeg_bin_dir=ffmpeg_bin_dir, cancel_callback=cancel_callback)
            with tokenized:
                positions = int(context._lib.mtmd_helper_get_n_pos(tokenized._chunks))
                if positions <= 0 or positions + max_tokens >= model._n_ctx:
                    raise ValueError("Description request exceeds the model context window")
                stats.update(tokenized.media_info, input_positions=positions)
                n_past = context.evaluate_prompt(tokenized, cancel_callback=cancel_callback)
            if n_past + max_tokens >= model._n_ctx:
                raise ValueError("Description request exceeds the model context window")
            yield from model._generate_from_n_past(n_past, max_tokens, None, cancel_callback,
                                                  generation_stats=stats)
        except GeneratorExit:
            stats.update(finish_reason="cancelled", complete=False)
            raise
        except BaseException as exc:
            cancelled = isinstance(exc, MultimodalCancelledError)
            if cancel_callback is not None:
                try:
                    cancelled = cancelled or bool(cancel_callback())
                except BaseException:
                    cancelled = True
            stats.update(finish_reason="cancelled" if cancelled else "error", complete=False)
            if cancelled:
                raise MultimodalCancelledError("Media description was cancelled") from exc
            raise
        finally:
            model._set_abort_callback(None)

    output = generate()
    return output if stream else "".join(output)
