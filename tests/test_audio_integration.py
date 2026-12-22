"""Optional upstream-model integration tests configured entirely by paths."""

import json
import os
from pathlib import Path

import pytest

from llama_cpp_py_sync import Llama


@pytest.mark.integration
def test_upstream_embedding_model():
    path = os.environ.get("LLAMA_TEST_EMBEDDING_MODEL")
    if not path:
        pytest.skip("set LLAMA_TEST_EMBEDDING_MODEL to an upstream-supported GGUF")
    with Llama(path, embedding=True, n_ctx=512, n_batch=512, n_gpu_layers=99) as model:
        vector = model.get_embeddings("binding integration test")
        assert len(vector) == model.n_embd
        assert any(vector)


@pytest.mark.integration
def test_upstream_asr_model():
    model_path = os.environ.get("LLAMA_TEST_ASR_MODEL")
    projector = os.environ.get("LLAMA_TEST_ASR_PROJECTOR")
    audio = os.environ.get("LLAMA_TEST_ASR_AUDIO")
    if not all((model_path, projector, audio)):
        pytest.skip("set LLAMA_TEST_ASR_MODEL, LLAMA_TEST_ASR_PROJECTOR, and LLAMA_TEST_ASR_AUDIO")
    with Llama(model_path, n_ctx=4096, n_gpu_layers=99) as model:
        assert model.transcribe(audio, projector_path=projector, max_tokens=64).strip()


@pytest.mark.integration
def test_upstream_tts_model():
    model_path = os.environ.get("LLAMA_TEST_TTS_MODEL")
    projector = os.environ.get("LLAMA_TEST_TTS_PROJECTOR")
    if not model_path or not projector:
        pytest.skip("set LLAMA_TEST_TTS_MODEL and LLAMA_TEST_TTS_PROJECTOR")
    with Llama(model_path, n_ctx=2048, n_gpu_layers=99) as model:
        result = model.generate_audio(
            "This is an integration test.", projector_path=projector, max_frames=8, seed=1
        )
        assert result.data
        assert result.sample_rate > 0


@pytest.mark.integration
@pytest.mark.parametrize("modality", ["audio", "video"])
def test_upstream_media_description(modality):
    """Native execution check; task factuality is assessed by the fixture owner."""
    prefix = "LLAMA_TEST_MEDIA_" + modality.upper()
    paths = [os.environ.get(prefix + suffix) for suffix in ("_MODEL", "_PROJECTOR", "_INPUT")]
    if not all(paths):
        pytest.skip("set " + prefix + "_{MODEL,PROJECTOR,INPUT} for a native description check")
    model_path, projector, source = paths
    receipt = {"modality": modality, "runtime_status": "FAIL", "quality_status": "NOT_ASSESSED",
               "model": Path(model_path).name, "projector": Path(projector).name}
    try:
        with Llama(model_path, n_ctx=8192, n_batch=512, n_gpu_layers=99) as model:
            capabilities = model.get_capabilities(projector_path=projector)
            assert capabilities["input_audio" if modality == "audio" else "input_video"] is True
            receipt["input_capability"] = True
            output = getattr(model, "describe_" + modality)(
                source, projector_path=projector, max_tokens=256, seed=42)
            receipt.update(text=output, input_info=dict(model.last_media_info))
            assert output.strip()
            assert model.last_media_info["input_positions"] > 0
            assert model.last_media_info["finish_reason"] in {"stop", "length"}
            if modality == "video":
                assert model.last_media_info["native_video"] is True
                assert model.last_media_info["decoded_frames"] > 1
                assert model.last_media_info["timestamp_text"]
        receipt.update(runtime_status="PASS", quality_status="REVIEW_REQUIRED", model_closed=True)
    except Exception as error:
        receipt["error_type"] = type(error).__name__
        raise
    finally:
        destination = os.environ.get("LLAMA_TEST_MEDIA_REPORT_DIR")
        if destination:
            directory = Path(destination)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / (modality + "-description.json")).write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
