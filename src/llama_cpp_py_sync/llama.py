"""
High-level Llama class for easy model interaction.

This provides a thin wrapper around the llama.cpp C API for common operations
like loading models, tokenizing text, and generating completions.
"""

from __future__ import annotations

import codecs
import math
import operator
import os
import re
import time
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Sequence
from weakref import WeakSet

from llama_cpp_py_sync._cffi_bindings import get_ffi, get_lib
from llama_cpp_py_sync.constraints import resolve_grammar


class NativeDecodeError(RuntimeError):
    """A failed native decode with its exact status code."""

    def __init__(self, code):
        self.code = int(code)
        super().__init__(f'llama_decode failed with code {self.code}')


# `ggml_type` values accepted for the KV cache. Kept to the types that are
# actually useful for type_k / type_v rather than mirroring the whole enum.
GGML_KV_TYPES: dict[str, int] = {
    "f32": 0,
    "f16": 1,
    "q4_0": 2,
    "q4_1": 3,
    "q5_0": 6,
    "q5_1": 7,
    "q8_0": 8,
    "bf16": 30,
}


# `llama_load_mode` values, keyed by the names llama_load_mode_from_str accepts.
LLAMA_LOAD_MODES: dict[str, int] = {
    "none": 0,
    "mmap": 1,
    "mlock": 2,
    "dio": 3,
}


POOLING_TYPES: dict[str, int] = {
    "unspecified": -1,
    "none": 0,
    "mean": 1,
    "cls": 2,
    "last": 3,
    "rank": 4,
}

LLAMA_SPLIT_MODES: dict[str, int] = {
    "none": 0,
    "layer": 1,
    "row": 2,
    "tensor": 3,
}


def _configure_gpu_split(ffi, lib, model_params, split_mode, main_gpu, tensor_split):
    """Validate native placement controls and retain their pointer storage."""
    if split_mode is not None:
        if isinstance(split_mode, str):
            key = split_mode.strip().lower()
            if key not in LLAMA_SPLIT_MODES:
                raise ValueError("split_mode must be none, layer, row, or tensor")
            mode = LLAMA_SPLIT_MODES[key]
        else:
            if isinstance(split_mode, bool):
                raise ValueError("split_mode must be a split-mode name or integer")
            mode = operator.index(split_mode)
            if mode not in LLAMA_SPLIT_MODES.values():
                raise ValueError("Unknown split_mode value")
        model_params.split_mode = mode

    max_devices = int(lib.llama_max_devices())
    if main_gpu is not None:
        if isinstance(main_gpu, bool):
            raise ValueError("main_gpu must be a nonnegative integer")
        gpu = operator.index(main_gpu)
        if not 0 <= gpu < max_devices:
            raise ValueError("main_gpu exceeds the native device-index capacity")
        # This bounds the ABI index; it does not prove this GPU is installed.
        model_params.main_gpu = gpu

    if tensor_split is None:
        return None
    if isinstance(tensor_split, (str, bytes)):
        raise ValueError("tensor_split must be a sequence of numeric proportions")
    proportions = [float(value) for value in tensor_split]
    if not 1 <= len(proportions) <= max_devices:
        raise ValueError("tensor_split must contain 1 to llama_max_devices() proportions")
    if any(not math.isfinite(value) or value < 0 for value in proportions):
        raise ValueError("tensor_split proportions must be finite and nonnegative")
    total = sum(proportions)
    if not 0 < total <= 3.4028234663852886e38:
        raise ValueError("tensor_split must have a positive, float32-safe total")
    # Upstream reads llama_max_devices() floats, even for a shorter user list.
    # Zero padding prevents out-of-bounds reads. Keep this allocation alive for
    # the model lifetime rather than assigning a temporary CFFI pointer.
    buffer = ffi.new("float[]", proportions + [0.0] * (max_devices - len(proportions)))
    if not any(buffer):
        raise ValueError("tensor_split proportions underflow the native float32 representation")
    model_params.tensor_split = buffer
    return buffer


def _resolve_ggml_type(value: int | str) -> int:
    """Map a ggml type name to its enum value, passing ints through."""
    if isinstance(value, str):
        key = value.strip().lower()
        if key not in GGML_KV_TYPES:
            raise ValueError(
                f"Unknown KV cache type {value!r}; expected one of "
                f"{', '.join(sorted(GGML_KV_TYPES))} or a ggml_type int."
            )
        return GGML_KV_TYPES[key]
    return int(value)


def _resolve_pooling_type(value: int | str) -> int:
    if isinstance(value, str):
        key = value.strip().lower()
        if key not in POOLING_TYPES:
            raise ValueError(
                f"Unknown pooling type {value!r}; expected one of "
                f"{', '.join(POOLING_TYPES)} or a llama_pooling_type int."
            )
        return POOLING_TYPES[key]
    return int(value)


_ASR_TEXT_TAG_RE = re.compile(r"</?asr_text>", re.IGNORECASE)
_ASR_LANGUAGE_TAG_RE = re.compile(
    r"<\|(?P<language>[A-Za-z][A-Za-z0-9_-]{1,15})\|>"
)


def _clean_asr_text(text: str) -> str:
    """Remove ASR result wrappers without interpreting language tags."""
    text = _ASR_LANGUAGE_TAG_RE.sub("", text)
    text = _ASR_TEXT_TAG_RE.sub("", text)
    return text.strip()


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_tokens: int = 256
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    repeat_penalty: float = 1.1
    repeat_last_n: int = 64
    seed: int = -1
    stop_sequences: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GeneratedAudio:
    """Audio returned by :meth:`Llama.generate_audio`."""

    data: bytes
    sample_rate: int
    format: str
    n_samples: int


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured partial or final transcription text."""

    text: str
    partial: bool = False


class Llama:
    """
    High-level wrapper for llama.cpp model inference.

    This class provides a simple interface for loading GGUF models and generating text.
    It automatically manages the model context and provides convenient methods for
    common operations.

    Example:
        >>> llm = Llama("model.gguf", n_ctx=2048, n_gpu_layers=35)
        >>> response = llm.generate("Hello, world!", max_tokens=100)
        >>> print(response)
    """


    def __init__(
        self,
        model_path: str,
        n_ctx: int = 512,
        n_batch: int = 512,
        n_threads: int | None = None,
        n_gpu_layers: int = 0,
        n_ubatch: int | None = None,
        n_threads_batch: int | None = None,
        seed: int = -1,
        use_mmap: bool = True,
        use_mlock: bool = False,
        load_mode: int | str | None = None,
        verbose: bool = False,
        embedding: bool = False,
        flash_attn_type: int | None = None,
        type_k: int | str | None = None,
        type_v: int | str | None = None,
        offload_kqv: bool | None = None,
        op_offload: bool | None = None,
        pooling_type: int | str | None = None,
        n_seq_max: int = 1,
        split_mode: int | str | None = None,
        main_gpu: int | None = None,
        tensor_split: Sequence[float] | None = None,
        rpc_servers: Sequence[str] | None = None,
        rpc_streams: Sequence | None = None,
    ):
        """
        Initialize the Llama model.

        Args:
            model_path: Path to the GGUF model file.
            n_ctx: Context size (max tokens in context window).
            n_batch: Logical maximum batch size for prompt processing (llama_decode).
            n_threads: Number of generation threads (default: auto-detect).
            n_gpu_layers: Number of layers to offload to GPU.
            n_ubatch: Physical microbatch size; capped by ``n_batch``. Defaults to ``n_batch``.
            n_threads_batch: Threads for prompt/batch processing; defaults to ``n_threads``.
            seed: Random seed for sampling (-1 for random).
            use_mmap: Whether to use memory mapping for model loading. Ignored
                when ``load_mode`` is given.
            use_mlock: Whether to lock model in memory. Ignored when
                ``load_mode`` is given.
            load_mode: ``llama_load_mode`` value or name (``"none"``, ``"mmap"``,
                ``"mlock"``, ``"dio"``). Supersedes ``use_mmap`` / ``use_mlock``,
                which llama.cpp folded into this enum. Note ``"mlock"`` implies
                mmap, and ``"dio"`` selects direct I/O.
            verbose: Whether to print verbose output.
            embedding: Whether to enable embedding mode.
            flash_attn_type: ``llama_flash_attn_type`` value (e.g. 0 off, 1 on, -1 auto).
                If ``None``, uses ``LLAMA_FLASH_ATTENTION`` env (same rules as before).
            type_k: KV cache data type for keys, as a ``ggml_type`` value or a
                name such as ``"f16"`` or ``"q8_0"``. ``None`` keeps the
                llama.cpp default. Quantizing the KV cache trades a little
                quality for a large reduction in KV memory at high ``n_ctx``.
            type_v: KV cache data type for values; see ``type_k``. Note that
                llama.cpp requires flash attention for a quantized V cache.
            offload_kqv: Whether to keep the KV cache on the GPU. ``None``
                keeps the llama.cpp default.
            op_offload: Whether to offload host tensor operations to the device.
            pooling_type: Embedding pooling mode, such as ``"mean"`` or
                ``"none"``. ``None`` keeps the model/upstream default.
            n_seq_max: Maximum number of native sequences. Increase this for
                true batched embedding requests.
            split_mode: Native GPU placement: "none", "layer", "row", or
                experimental "tensor", or the corresponding enum integer.
                None preserves the native default. Backend/model support varies.
            main_gpu: Native GPU index for "none" mode. None keeps the default.
            tensor_split: Relative GPU proportions, e.g. [3, 1]. None keeps
                native automatic placement. This does not connect remote nodes.
            rpc_servers: Explicit native RPC host:port endpoints. Traffic is
                unencrypted; use trusted endpoints or authenticated tunnels.
            rpc_streams: Caller-owned RPCStream connections. The caller owns
                authentication, encryption and closure after model shutdown.
                Cannot be combined with rpc_servers.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self.model_path = str(model_path)
        self._lib = get_lib()
        self._ffi = get_ffi()
        self._model = None
        self._ctx = None
        self._sampler = None
        self._vocab = None
        self._abort_callback = None
        self._verbose = verbose
        self._embedding = embedding
        self._n_ctx = n_ctx
        if n_seq_max <= 0:
            raise ValueError("n_seq_max must be positive")
        self._n_seq_max = int(n_seq_max)
        self._pooling_type_requested = (
            None if pooling_type is None else _resolve_pooling_type(pooling_type)
        )
        self._multimodal_context = None
        self._multimodal_context_options = None
        # Prompt evaluation must be chunked to this width: llama_decode asserts
        # on any batch wider than the context's n_batch.
        self._n_batch = max(1, int(n_batch))

        self._lib.llama_backend_init()

        model_params = self._lib.llama_model_default_params()
        model_params.n_gpu_layers = n_gpu_layers
        self._devices_buffer = None
        if rpc_servers is not None and rpc_streams is not None:
            raise ValueError("Select rpc_servers or rpc_streams, not both")
        if rpc_servers is not None or rpc_streams is not None:
            from llama_cpp_py_sync.rpc import rpc_devices, rpc_stream_devices

            devices = rpc_devices(rpc_servers) if rpc_streams is None else rpc_stream_devices(rpc_streams)
            self._devices_buffer = self._ffi.new(
                "ggml_backend_dev_t[]", devices + [self._ffi.NULL]
            )
            model_params.devices = self._devices_buffer
        self._tensor_split_buffer = _configure_gpu_split(
            self._ffi, self._lib, model_params, split_mode, main_gpu, tensor_split
        )
        # llama.cpp folded use_mmap / use_mlock / use_direct_io into a single
        # llama_load_mode enum. An explicit load_mode wins; otherwise the legacy
        # booleans are translated, with mlock implying mmap as upstream defines.
        mode = self._resolve_load_mode(load_mode) if load_mode is not None else (
            2 if use_mlock else 1 if use_mmap else 0
        )
        self._configure_model_loading(model_params, mode)

        if self._verbose:
            print(f"Loading model from {model_path}...")

        self._model = self._lib.llama_model_load_from_file(
            model_path.encode("utf-8"),
            model_params,
        )

        if self._model == self._ffi.NULL:
            raise RuntimeError(f"Failed to load model from {model_path}")

        self._prefix_lm = self._detect_prefix_lm()
        ctx_params = self._lib.llama_context_default_params()
        ctx_params.n_ctx = n_ctx
        ctx_params.n_batch = n_batch
        ubatch = n_ubatch if n_ubatch is not None else n_batch
        ctx_params.n_ubatch = max(1, min(n_batch, ubatch))
        ctx_params.n_seq_max = self._n_seq_max
        n_thr = n_threads if n_threads else os.cpu_count() or 4
        ctx_params.n_threads = n_thr
        ctx_params.n_threads_batch = (
            n_threads_batch if n_threads_batch is not None else n_thr
        )
        # Audio generation needs the backbone's hidden states even when its
        # projector is attached later. Diffusion evaluates the full noncausal
        # sequence, but only needs logits at unresolved output positions;
        # requesting embeddings forces every prompt position to be an output.
        ctx_params.embeddings = bool(embedding) or not self._lib.llama_model_is_diffusion(self._model)
        if type_k is not None:
            ctx_params.type_k = _resolve_ggml_type(type_k)
        if type_v is not None:
            ctx_params.type_v = _resolve_ggml_type(type_v)
        if offload_kqv is not None:
            ctx_params.offload_kqv = bool(offload_kqv)
        if op_offload is not None:
            ctx_params.op_offload = bool(op_offload)
        if self._pooling_type_requested is not None:
            ctx_params.pooling_type = self._pooling_type_requested
        if flash_attn_type is not None:
            ctx_params.flash_attn_type = flash_attn_type
        else:
            flash_env = os.environ.get("LLAMA_FLASH_ATTENTION", "0").strip()
            if flash_env.lower() in ("auto", "-1"):
                ctx_params.flash_attn_type = -1
            elif flash_env.lower() not in ("0", "", "false", "off", "disabled"):
                ctx_params.flash_attn_type = 1
            else:
                ctx_params.flash_attn_type = 0

        if seed != -1:
            pass

        self._ctx = self._lib.llama_init_from_model(self._model, ctx_params)

        if self._ctx == self._ffi.NULL:
            self._lib.llama_model_free(self._model)
            raise RuntimeError("Failed to create model context")

        get_vocab = getattr(self._lib, "llama_model_get_vocab", None)
        if get_vocab is not None:
            self._vocab = get_vocab(self._model)
            if self._vocab == self._ffi.NULL:
                self._vocab = None

        self._setup_sampler(seed)

        if self._verbose:
            print("Model loaded successfully!")
            print(f"  Vocab size: {self.n_vocab}")
            print(f"  Context size: {self.n_ctx}")
            print(f"  Embedding size: {self.n_embd}")

    @staticmethod
    def _configure_model_loading(params, mode: int):
        """Apply the selected load mode to the matched native parameter ABI."""
        if hasattr(params, "load_mode"):
            params.load_mode = mode
            return
        if mode not in LLAMA_LOAD_MODES.values():
            raise ValueError("Unknown load mode for native boolean loading parameters")
        if mode == 3 and not hasattr(params, "use_direct_io"):
            raise ValueError("Native loading parameters do not support direct I/O")
        params.use_mmap = mode in (1, 2)
        params.use_mlock = mode == 2
        if hasattr(params, "use_direct_io"):
            params.use_direct_io = mode == 3

    def _resolve_load_mode(self, value: int | str) -> int:
        """Map a load-mode name to its enum value, passing ints through.

        Resolved in Python on purpose: llama.cpp's ``llama_load_mode_from_str``
        throws ``std::invalid_argument`` for an unknown name, and a C++
        exception crossing the CFFI boundary terminates the process instead of
        raising. Names mirror that function's accepted set.
        """
        if not isinstance(value, str):
            return int(value)
        key = value.strip().lower()
        if key not in LLAMA_LOAD_MODES:
            raise ValueError(
                f"Unknown load mode {value!r}; expected one of "
                f"{', '.join(LLAMA_LOAD_MODES)} or a llama_load_mode int."
            )
        return LLAMA_LOAD_MODES[key]

    def _setup_sampler(self, seed: int = -1):
        """Set up the default sampler chain."""
        sampler_params = self._lib.llama_sampler_chain_default_params()
        self._sampler = self._lib.llama_sampler_chain_init(sampler_params)

        self._lib.llama_sampler_chain_add(
            self._sampler,
            self._lib.llama_sampler_init_top_k(40)
        )
        self._lib.llama_sampler_chain_add(
            self._sampler,
            self._lib.llama_sampler_init_top_p(0.95, 1)
        )
        self._lib.llama_sampler_chain_add(
            self._sampler,
            self._lib.llama_sampler_init_min_p(0.05, 1)
        )
        self._lib.llama_sampler_chain_add(
            self._sampler,
            self._lib.llama_sampler_init_temp(0.8)
        )

        actual_seed = seed if seed != -1 else int.from_bytes(os.urandom(4), "little")
        self._lib.llama_sampler_chain_add(
            self._sampler,
            self._lib.llama_sampler_init_dist(actual_seed)
        )

    def __del__(self):
        """Clean up resources."""
        self.close()

    def close(self):
        """Explicitly release model resources."""
        if getattr(self, '_assistant_heads', None):
            raise RuntimeError('Close paired assistants before closing their target')
        self._tts_prompt_renderer = None
        if getattr(self, "_multimodal_context", None) is not None:
            self._multimodal_context.close()
            self._multimodal_context = None
            self._multimodal_context_options = None
        if hasattr(self, "_sampler") and self._sampler is not None:
            self._lib.llama_sampler_free(self._sampler)
            self._sampler = None
        if hasattr(self, "_ctx") and self._ctx is not None:
            self._lib.llama_free(self._ctx)
            self._ctx = None
        if hasattr(self, "_model") and self._model is not None:
            self._lib.llama_model_free(self._model)
            self._model = None

    def _register_assistant_head(self, head):
        """Register a borrowing context without transferring model ownership."""
        heads = getattr(self, '_assistant_heads', None)
        if heads is None:
            heads = self._assistant_heads = WeakSet()
        if heads:
            raise RuntimeError('The target already has a paired assistant')
        heads.add(head)

    def _unregister_assistant_head(self, head):
        heads = getattr(self, '_assistant_heads', None)
        if heads is not None:
            heads.discard(head)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    @property
    def n_vocab(self) -> int:
        """Get vocabulary size."""
        if self._vocab is not None:
            n_tokens = getattr(self._lib, "llama_vocab_n_tokens", None)
            if n_tokens is not None:
                return int(n_tokens(self._vocab))
            n_vocab = getattr(self._lib, "llama_n_vocab", None)
            if n_vocab is not None:
                return int(n_vocab(self._vocab))
        raise RuntimeError("Vocab handle is not available; bindings may be out of sync")

    @property
    def n_ctx(self) -> int:
        """Get context size."""
        return self._lib.llama_n_ctx(self._ctx)

    @property
    def n_embd(self) -> int:
        """Get embedding dimension."""
        return self._lib.llama_model_n_embd(self._model)

    @property
    def n_embd_out(self) -> int:
        """Get the native output embedding dimension."""
        fn = getattr(self._lib, "llama_model_n_embd_out", None)
        return int(fn(self._model)) if fn is not None else self.n_embd

    @property
    def pooling_type(self) -> int:
        """Get the effective native embedding pooling type."""
        fn = getattr(self._lib, "llama_pooling_type", None)
        if fn is None:
            return self._pooling_type_requested if self._pooling_type_requested is not None else -1
        return int(fn(self._ctx))

    @property
    def n_seq_max(self) -> int:
        """Get the effective native sequence capacity."""
        fn = getattr(self._lib, "llama_n_seq_max", None)
        return int(fn(self._ctx)) if fn is not None else self._n_seq_max

    def _embedding_capabilities(self) -> dict[str, Any]:
        def has(name: str) -> bool:
            return getattr(self._lib, name, None) is not None
        return {
            "pooling": {
                "upstream_c_api": has("llama_pooling_type"),
                "python_control": self._pooling_type_requested is not None,
                "values": dict(POOLING_TYPES),
            },
            "normalization": {
                "upstream_c_api": False,
                "python_postprocess": True,
                "modes": ["none", "max_abs", "taxicab", "euclidean", "p-norm"],
            },
            "batched_inputs": {
                "upstream_c_api": has("llama_batch_init") and has("llama_decode"),
                "python_interface": hasattr(self, "get_embeddings_batch"),
                "native_sequence_capacity": self.n_seq_max,
            },
            "per_token": {
                "upstream_c_api": has("llama_get_embeddings_ith"),
                "requires_pooling": "none",
            },
            "model_offload": {
                "n_gpu_layers": True,
                "offload_kqv": True,
                "op_offload": True,
                "gpu_backend": bool(getattr(self._lib, "llama_supports_gpu_offload", lambda: False)()),
            },
        }

    @property
    def capabilities(self) -> dict[str, Any]:
        """Report text and, after setup, multimodal model capabilities."""
        multimodal = getattr(self, "_multimodal_capabilities", None)
        if multimodal is not None:
            return dict(multimodal)
        return {
            "multimodal": False,
            "modalities": ["text"],
            "multiple_images": False,
            "projector_path": None,
            "projector_type": None,
            "embedding_capabilities": self._embedding_capabilities(),
        }

    def _model_metadata(self) -> dict[str, str]:
        """Read GGUF metadata through llama.cpp without interpreting model names."""
        result: dict[str, str] = {}
        count_fn = getattr(self._lib, "llama_model_meta_count", None)
        key_fn = getattr(self._lib, "llama_model_meta_key_by_index", None)
        value_fn = getattr(self._lib, "llama_model_meta_val_str_by_index", None)
        if count_fn is None or key_fn is None or value_fn is None:
            return result
        for index in range(max(0, int(count_fn(self._model)))):
            key_size = int(key_fn(self._model, index, self._ffi.NULL, 0))
            value_size = int(value_fn(self._model, index, self._ffi.NULL, 0))
            if key_size < 0 or value_size < 0:
                continue
            key_buf = self._ffi.new("char[]", key_size + 1)
            value_buf = self._ffi.new("char[]", value_size + 1)
            if key_fn(self._model, index, key_buf, key_size + 1) < 0:
                continue
            if value_fn(self._model, index, value_buf, value_size + 1) < 0:
                continue
            result[self._ffi.string(key_buf).decode("utf-8", "replace")] = (
                self._ffi.string(value_buf).decode("utf-8", "replace")
            )
        return result

    def _native_audio_languages(self) -> list[str]:
        """Expose language tokens supplied by the native vocabulary, when present."""
        if self._vocab is None:
            return []
        get_text = getattr(self._lib, "llama_vocab_get_text", None)
        if get_text is None:
            return []
        prefix = "<|codec_language_"
        suffix = "|>"
        languages: set[str] = set()
        for token in range(self.n_vocab):
            pointer = get_text(self._vocab, token)
            if pointer == self._ffi.NULL:
                continue
            piece = self._ffi.string(pointer).decode("utf-8", "replace")
            if piece.startswith(prefix) and piece.endswith(suffix):
                languages.add(piece[len(prefix) : -len(suffix)])
        return sorted(languages)

    def get_capabilities(
        self,
        projector_path: str | os.PathLike[str] | None = None,
        *,
        discover_projector: bool = True,
        projector_use_gpu: bool = True,
        projector_device: str | None = None,
    ) -> dict[str, Any]:
        """Inspect GGUF and native llama.cpp/mtmd capabilities.

        Supplying a projector path performs full native compatibility checking.
        Automatic discovery follows the same conventions as multimodal chat.
        """
        metadata = self._model_metadata()
        has_encoder_fn = getattr(self._lib, "llama_model_has_encoder", None)
        has_decoder_fn = getattr(self._lib, "llama_model_has_decoder", None)
        result: dict[str, Any] = {
            "text_generation": bool(has_decoder_fn(self._model)) if has_decoder_fn else True,
            "embeddings": bool(self._embedding),
            "embedding_capabilities": self._embedding_capabilities(),
            "encoder": bool(has_encoder_fn(self._model)) if has_encoder_fn else None,
            "decoder": bool(has_decoder_fn(self._model)) if has_decoder_fn else None,
            "modalities": ["text"],
            "projector_path": None,
            "input_audio": False,
            "input_video": False,
            "audio_generation": False,
            "supported_languages": self._native_audio_languages(),
            "preset_timbres": [],
            "speaker_references": False,
            "generation_options": [],
            "metadata": metadata,
        }
        try:
            context = self._get_multimodal_context(
                projector_path,
                discover_projector=discover_projector,
                use_gpu=projector_use_gpu,
                device=projector_device,
                warmup=False,
            )
            result.update(context.capabilities)
            result["supported_languages"] = self._native_audio_languages()
            result["speaker_references"] = bool(result.get("speaker_references"))
        except FileNotFoundError:
            if projector_path is not None:
                raise
        return result

    def _get_multimodal_context(
        self,
        projector_path: str | os.PathLike[str] | None,
        *,
        discover_projector: bool,
        use_gpu: bool,
        device: Any = None,
        n_threads: int | None = None,
        flash_attn_type: int | None = None,
        warmup: bool = True,
        cancel_callback: Callable[[], bool] | None = None,
    ) -> Any:
        """Load one projector context and keep it for subsequent turns."""
        from llama_cpp_py_sync.multimodal import MultimodalContext

        if cancel_callback is not None:
            from llama_cpp_py_sync.multimodal import _check_cancelled
            _check_cancelled(cancel_callback)

        requested_path = None if projector_path is None else os.path.abspath(str(projector_path))
        options = (
            requested_path,
            bool(discover_projector),
            bool(use_gpu),
            device,
            n_threads,
            flash_attn_type,
        )
        current = self._multimodal_context
        if current is not None and self._multimodal_context_options == options:
            return current
        if current is not None:
            current.close()
            self._multimodal_context = None
            self._multimodal_context_options = None
        context = MultimodalContext(
            self,
            projector_path,
            discover_projector=discover_projector,
            use_gpu=use_gpu,
            device=device,
            n_threads=n_threads,
            flash_attn_type=flash_attn_type,
            warmup=warmup,
            **({"cancel_callback": cancel_callback} if cancel_callback is not None else {}),
        )
        self._multimodal_context = context
        self._multimodal_context_options = options
        return context

    @property
    def n_layer(self) -> int:
        """Get number of layers."""
        return self._lib.llama_model_n_layer(self._model)

    @property
    def bos_token(self) -> int:
        """Get beginning-of-sequence token ID."""
        if self._vocab is None:
            raise RuntimeError("Vocab handle is not available; bindings may be out of sync")
        fn = getattr(self._lib, "llama_vocab_bos", None) or getattr(self._lib, "llama_token_bos", None)
        if fn is None:
            raise RuntimeError("No BOS token API available in llama library")
        return int(fn(self._vocab))

    @property
    def eos_token(self) -> int:
        """Get end-of-sequence token ID."""
        if self._vocab is None:
            raise RuntimeError("Vocab handle is not available; bindings may be out of sync")
        fn = getattr(self._lib, "llama_vocab_eos", None) or getattr(self._lib, "llama_token_eos", None)
        if fn is None:
            raise RuntimeError("No EOS token API available in llama library")
        return int(fn(self._vocab))

    def tokenize(
        self,
        text: str,
        add_special: bool = True,
        parse_special: bool = False
    ) -> list[int]:
        """
        Tokenize text into token IDs.

        Args:
            text: Text to tokenize.
            add_special: Whether to add special tokens (BOS, etc.).
            parse_special: Whether to parse special tokens in text.

        Returns:
            List of token IDs.
        """
        text_bytes = text.encode("utf-8")
        max_tokens = len(text_bytes) + 16

        tokens = self._ffi.new(f"llama_token[{max_tokens}]")

        n_tokens = self._lib.llama_tokenize(
            self._vocab,
            text_bytes,
            len(text_bytes),
            tokens,
            max_tokens,
            add_special,
            parse_special
        )

        if n_tokens < 0:
            max_tokens = -n_tokens
            tokens = self._ffi.new(f"llama_token[{max_tokens}]")
            n_tokens = self._lib.llama_tokenize(
                self._vocab,
                text_bytes,
                len(text_bytes),
                tokens,
                max_tokens,
                add_special,
                parse_special
            )

        return [tokens[i] for i in range(n_tokens)]

    def detokenize(
        self,
        tokens: list[int],
        remove_special: bool = False,
        unparse_special: bool = True
    ) -> str:
        """
        Convert token IDs back to text.

        Args:
            tokens: List of token IDs.
            remove_special: Whether to remove special tokens.
            unparse_special: Whether to render special tokens as text.

        Returns:
            Decoded text string.
        """
        if not tokens:
            return ""

        tokens_arr = self._ffi.new(f"llama_token[{len(tokens)}]")
        for i, tok in enumerate(tokens):
            tokens_arr[i] = tok

        buf_size = len(tokens) * 16
        buf = self._ffi.new(f"char[{buf_size}]")

        n_chars = self._lib.llama_detokenize(
            self._vocab,
            tokens_arr,
            len(tokens),
            buf,
            buf_size,
            remove_special,
            unparse_special
        )

        if n_chars < 0:
            buf_size = -n_chars
            buf = self._ffi.new(f"char[{buf_size}]")
            n_chars = self._lib.llama_detokenize(
                self._vocab,
                tokens_arr,
                len(tokens),
                buf,
                buf_size,
                remove_special,
                unparse_special
            )

        return self._ffi.string(buf, n_chars).decode("utf-8", errors="replace")

    def token_to_piece(self, token: int) -> str:
        """Convert a single token to its string representation."""
        return self._token_to_bytes(token).decode("utf-8", errors="replace")

    def _token_to_bytes(self, token: int) -> bytes:
        size = 128
        buf = self._ffi.new(f"char[{size}]")
        n = self._lib.llama_token_to_piece(self._vocab, token, buf, size, 0, False)
        if n < 0:
            size = -n
            buf = self._ffi.new(f"char[{size}]")
            n = self._lib.llama_token_to_piece(self._vocab, token, buf, size, 0, False)
        if n < 0 or n > size:
            raise RuntimeError("Unable to read token piece bytes")
        return bytes(self._ffi.buffer(buf, n))

    def _eval_tokens(self, tokens: list[int], n_past: int) -> int:
        """Evaluate tokens and update the context.

        The batch is split into ``n_batch``-wide chunks. llama_decode asserts
        (aborting the process, not raising) when handed more tokens than the
        context's ``n_batch``, so a long prompt must never be submitted whole.
        Logits are requested only for the very last token, which is all the
        sampler needs.
        """
        if not tokens:
            return n_past
        if n_past == 0 and getattr(self, '_prefix_lm', False):
            return Llama.prefill_prefix_tokens(self, tokens)

        total = len(tokens)
        offset = 0

        while offset < total:
            chunk = tokens[offset : offset + self._n_batch]
            is_last_chunk = offset + len(chunk) >= total
            batch = self._lib.llama_batch_init(len(chunk), 0, 1)

            try:
                batch.n_tokens = len(chunk)
                for i, token in enumerate(chunk):
                    batch.token[i] = token
                    batch.pos[i] = n_past + offset + i
                    batch.n_seq_id[i] = 1
                    batch.seq_id[i][0] = 0
                    batch.logits[i] = 0

                if is_last_chunk:
                    batch.logits[len(chunk) - 1] = 1

                result = self._lib.llama_decode(self._ctx, batch)
                if result != 0:
                    raise NativeDecodeError(result)
                Llama._record_evaluated_tokens(self, chunk, n_past + offset)
            finally:
                self._lib.llama_batch_free(batch)

            offset += len(chunk)

        return n_past + total

    def _record_evaluated_tokens(self, tokens, position):
        """Track only tokens actually retained in the native target context."""
        tracked = getattr(self, '_chat_cache_tokens', None)
        if tracked is not None:
            if len(tracked) == position:
                tracked.extend(tokens)
            else:
                self._chat_cache_tokens = None
                self._chat_cache_key = None

    def _sample_token(self) -> int:
        """Sample the next token from the model's output."""
        return self._lib.llama_sampler_sample(self._sampler, self._ctx, -1)

    def _clear_context_state(self) -> None:
        """Clear KV-cache / memory state so a new prompt can start at position 0."""
        self._chat_cache_key = None
        self._chat_cache_tokens = None
        clear_fn = getattr(self._lib, "llama_kv_cache_clear", None)
        if clear_fn is not None:
            clear_fn(self._ctx)
            return

        # Newer llama.cpp exposes KV-cache as a "memory module".
        get_mem = getattr(self._lib, "llama_get_memory", None)
        mem_clear = getattr(self._lib, "llama_memory_clear", None)
        if get_mem is not None and mem_clear is not None:
            mem = get_mem(self._ctx)
            if mem != self._ffi.NULL:
                mem_clear(mem, True)
                return

    def _prepare_chat_prefix(self, tokens: list[int], cache_key: str | None) -> tuple[int, str]:
        """Reuse only verified decoded tokens from the same caller-owned session.

        Recurrent/hybrid memory may reject partial removal. In that case clear
        the entire context, including any attention cells already removed.
        No native state is serialized or restored through Python.
        """
        if getattr(self, '_prefix_lm', False):
            # Extending the bidirectional prompt changes old hidden states.
            # The complete-prefix evaluator owns the atomic native reset.
            self._chat_cache_tokens = self._chat_cache_key = None
            return 0, 'prefix_lm_full_prefill'
        cached = getattr(self, "_chat_cache_tokens", None)
        reason = "disabled" if cache_key is None else "session_changed"
        if cache_key is not None and cache_key == getattr(self, "_chat_cache_key", None) and cached:
            common = 0
            # Always evaluate at least one prompt token to obtain fresh logits.
            for left, right in zip(cached, tokens[:-1]):
                if left != right:
                    break
                common += 1
            if common == len(cached):
                return common, "prefix_hit"
            reason = "prefix_changed"
            if common:
                removed = False
                remove = getattr(self._lib, "llama_kv_cache_seq_rm", None)
                if remove is not None:
                    removed = bool(remove(self._ctx, 0, common, -1))
                else:
                    get_memory = getattr(self._lib, "llama_get_memory", None)
                    remove = getattr(self._lib, "llama_memory_seq_rm", None)
                    if get_memory is not None and remove is not None:
                        memory = get_memory(self._ctx)
                        if memory != self._ffi.NULL:
                            removed = bool(remove(memory, 0, common, -1))
                if removed:
                    self._chat_cache_tokens = cached[:common]
                    return common, "prefix_trimmed"
                reason = "rewind_unsupported"
        self._clear_context_state()
        if cache_key is not None:
            self._chat_cache_key = cache_key
            self._chat_cache_tokens = []
        return 0, reason

    def _configure_generation_sampler(
        self,
        temperature: float,
        top_k: int,
        top_p: float,
        min_p: float,
        repeat_penalty: float,
        repeat_last_n: int,
        seed: int | None,
        grammar: str | None = None,
        grammar_root: str = "root",
        *, frequency_penalty: float = 0.0, presence_penalty: float = 0.0,
    ) -> None:
        """Create the sampler chain used by text and multimodal requests."""
        if hasattr(self, "_sampler") and self._sampler is not None:
            self._lib.llama_sampler_free(self._sampler)

        sampler_params = self._lib.llama_sampler_chain_default_params()
        self._sampler = self._lib.llama_sampler_chain_init(sampler_params)
        self._lib.llama_sampler_chain_add(
            self._sampler,
            self._lib.llama_sampler_init_penalties(
                self.n_vocab,
                repeat_last_n,
                repeat_penalty,
                frequency_penalty,
                presence_penalty,
            ),
        )
        if grammar is not None:
            init_grammar = getattr(self._lib, "llama_sampler_init_grammar", None)
            if init_grammar is None:
                self._lib.llama_sampler_free(self._sampler)
                self._sampler = None
                raise RuntimeError(
                    "The loaded llama.cpp library does not expose llama_sampler_init_grammar"
                )
            if self._vocab is None:
                self._lib.llama_sampler_free(self._sampler)
                self._sampler = None
                raise RuntimeError("A vocabulary handle is required for grammar sampling")
            grammar_buffer = self._ffi.new("char[]", grammar.encode("utf-8"))
            root_buffer = self._ffi.new("char[]", grammar_root.encode("utf-8"))
            try:
                grammar_sampler = init_grammar(self._vocab, grammar_buffer, root_buffer)
            except BaseException:
                self._lib.llama_sampler_free(self._sampler)
                self._sampler = None
                raise
            if grammar_sampler == self._ffi.NULL:
                self._lib.llama_sampler_free(self._sampler)
                self._sampler = None
                raise ValueError("Failed to parse the supplied GBNF grammar")
            self._lib.llama_sampler_chain_add(self._sampler, grammar_sampler)
        self._lib.llama_sampler_chain_add(
            self._sampler, self._lib.llama_sampler_init_top_k(top_k)
        )
        self._lib.llama_sampler_chain_add(
            self._sampler, self._lib.llama_sampler_init_top_p(top_p, 1)
        )
        self._lib.llama_sampler_chain_add(
            self._sampler, self._lib.llama_sampler_init_min_p(min_p, 1)
        )
        self._lib.llama_sampler_chain_add(
            self._sampler, self._lib.llama_sampler_init_temp(temperature)
        )
        dist_seed = (
            int.from_bytes(os.urandom(4), "little")
            if seed is None
            else (int(seed) & 0xFFFFFFFF)
        )
        self._lib.llama_sampler_chain_add(
            self._sampler, self._lib.llama_sampler_init_dist(dist_seed)
        )

    def _set_abort_callback(self, cancel_callback: Callable[[], bool] | None) -> None:
        """Connect cancellation to llama.cpp's native decode abort hook."""
        setter = getattr(self._lib, "llama_set_abort_callback", None)
        if setter is None:
            return
        self._abort_callback = None
        if cancel_callback is None:
            setter(self._ctx, self._ffi.NULL, self._ffi.NULL)
            return

        def _abort(_data: Any) -> bool:
            try:
                return bool(cancel_callback())
            except BaseException:
                # Never let a Python exception cross the C callback boundary;
                # aborting is the safe outcome for a failed cancellation hook.
                return True

        self._abort_callback = self._ffi.callback(
            "ggml_abort_callback", _abort
        )
        setter(self._ctx, self._abort_callback, self._ffi.NULL)

    def _generate_from_n_past(
        self,
        n_past: int,
        max_tokens: int,
        stop_sequences: list[str] | None,
        cancel_callback: Callable[[], bool] | None = None,
        generation_stats: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        stops = list(stop_sequences or [])
        stats = generation_stats if generation_stats is not None else {}
        stats.update(finish_reason=None, output_tokens=0, complete=False)
        if any(not isinstance(value, str) or not value for value in stops):
            raise ValueError("Stop sequences must be nonempty strings")

        def release(text: str, *, final: bool = False) -> tuple[str, str, bool]:
            matches = [text.find(value) for value in stops if value in text]
            if matches:
                return text[:min(matches)], "", True
            keep = 0
            if not final:
                for value in stops:
                    for length in range(min(len(text), len(value) - 1), 0, -1):
                        if text.endswith(value[:length]):
                            keep = max(keep, length)
                            break
            return (text[:-keep], text[-keep:], False) if keep else (text, "", False)

        try:
            for _ in range(max_tokens):
                if cancel_callback is not None and cancel_callback():
                    stats["finish_reason"] = "cancelled"
                    raise RuntimeError("Generation was cancelled")

                new_token = self._sample_token()
                if self._lib.llama_vocab_is_eog(self._vocab, new_token):
                    stats["finish_reason"] = "stop"
                    break

                stats["output_tokens"] += 1  # Sampled output tokens, excluding EOG.
                pending += decoder.decode(self._token_to_bytes(new_token), final=False)
                piece, pending, stopped = release(pending)
                if piece:
                    yield piece
                if stopped:
                    stats.update(finish_reason="stop", complete=True)
                    return
                n_past = self._eval_tokens([new_token], n_past)
            if stats["finish_reason"] is None:
                stats["finish_reason"] = "length"
            pending += decoder.decode(b"", final=True)
            piece, _, _ = release(pending, final=True)
            if piece:
                yield piece
            stats["complete"] = stats["finish_reason"] == "stop"
        except GeneratorExit:
            stats.update(finish_reason="cancelled", complete=False)
            raise
        except BaseException:
            if stats["finish_reason"] != "cancelled":
                stats["finish_reason"] = "error"
            stats["complete"] = False
            raise

    def _format_chat_prompt(
        self,
        messages: Sequence[Mapping[str, Any]],
        multimodal_context: Any = None,
    ) -> tuple[str, list[tuple[str, bytes]]]:
        """Format ordered content parts while retaining mtmd markers and images."""
        if not messages:
            raise ValueError("messages must not be empty")

        marker = multimodal_context.marker if multimodal_context is not None else ""
        rendered: list[tuple[str, str]] = []
        images: list[tuple[str, bytes]] = []
        for message in messages:
            if not isinstance(message, Mapping):
                raise TypeError("Every chat message must be an object")
            role = message.get("role")
            if not isinstance(role, str) or not role:
                raise ValueError("Every chat message requires a non-empty role")
            content = message.get("content", "")
            if multimodal_context is None:
                if isinstance(content, str):
                    text = content
                elif isinstance(content, Sequence) and not isinstance(
                    content, (bytes, bytearray, memoryview)
                ):
                    text_parts: list[str] = []
                    for part in content:
                        if not isinstance(part, Mapping) or part.get("type") != "text":
                            raise ValueError(
                                "Image content requires multimodal_context; request was not downgraded"
                            )
                        text = part.get("text")
                        if not isinstance(text, str):
                            raise ValueError("Text content parts require a string text field")
                        text_parts.append(text)
                    text = "".join(text_parts)
                else:
                    raise TypeError("Message content must be text or an ordered content array")
            else:
                from llama_cpp_py_sync.multimodal import _normalise_content

                text, payloads = _normalise_content(content, multimodal_context.limits, marker)
                images.extend((payload.mime_type, payload.data) for payload in payloads)
            rendered.append((role, text))

        message_array = self._ffi.new("llama_chat_message[]", len(rendered))
        role_buffers: list[Any] = []
        content_buffers: list[Any] = []
        for index, (role, content_text) in enumerate(rendered):
            role_bytes = role.encode("utf-8")
            content_bytes = content_text.encode("utf-8")
            role_buffer = self._ffi.new("char[]", role_bytes)
            content_buffer = self._ffi.new("char[]", content_bytes)
            role_buffers.append(role_buffer)
            content_buffers.append(content_buffer)
            message_array[index].role = role_buffer
            message_array[index].content = content_buffer

        template = None
        if hasattr(self._lib, "llama_model_chat_template"):
            template = self._lib.llama_model_chat_template(self._model, self._ffi.NULL)
        if template not in (None, self._ffi.NULL):
            total_chars = sum(len(item[1].encode("utf-8")) for item in rendered)
            size = max(256, total_chars * 2 + 256)
            output = self._ffi.new(f"char[{size}]")
            result = self._lib.llama_chat_apply_template(
                template, message_array, len(rendered), True, output, size
            )
            # The C API returns the required byte count, not a negative size.
            # Reserve one extra byte for the native writer's terminator.
            if result >= size:
                if result >= 2**31 - 1:
                    raise ValueError("Chat template exceeds the native buffer limit")
                size = int(result) + 1
                output = self._ffi.new(f"char[{size}]")
                result = self._lib.llama_chat_apply_template(
                    template, message_array, len(rendered), True, output, size
                )
                if result >= size:
                    raise RuntimeError("Chat template output changed during buffer allocation")
            if result >= 0:
                return self._ffi.string(output, result).decode("utf-8", "replace"), images

        # Models without a built-in template still get deterministic role
        # boundaries.  The exact content-part order is retained above.
        fallback = "".join(f"{role}: {content}\n" for role, content in rendered)
        return fallback + "assistant:", images

    def get_diffusion_capacity(
        self, *, max_logits_bytes: int = 512 * 1024 * 1024,
        cancel_callback: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Return live native sequence/row limits for serialized diffusion use.

        max_sequence_tokens includes the input; logit_rows bounds output only
        when selected_outputs is true, otherwise it bounds the full sequence.
        Model weights and compute workspace must be admitted separately.
        supports_blockwise_refinement declares the optional block_length API.
        """
        from llama_cpp_py_sync._diffusion import diffusion_capacity

        return dict(diffusion_capacity(self, max_logits_bytes=max_logits_bytes, cancel_callback=cancel_callback),
                    supports_blockwise_refinement=True)

    def generate_diffusion(
        self, prompt: str, *, max_tokens: int = 128, steps: int | None = None,
        temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
        seed: int | None = None, stop_sequences: list[str] | None = None,
        cancel_callback: Callable[[], bool] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        max_logits_bytes: int = 512 * 1024 * 1024,
        return_details: bool = False,
        block_length: int | None = None,
    ) -> str | dict[str, Any]:
        """Generate stable text using a declared diffusion model.

        This uses full-sequence masked refinement, not autoregressive KV reuse.
        Both context batch widths must fit the prompt plus requested output.
        Progress reports refinement steps; draft text is not streamed.
        block_length optionally refines successive output blocks, retaining
        full noncausal attention. steps is the total budget across all blocks
        and must cover at least one step per block. None retains one block.
        With return_details, return text, stop_reason, input_tokens and
        output_tokens. Output counts the stable sequence before string stops
        and excludes the first end token and any padding beyond it.
        Cancellation raises concurrent.futures.CancelledError.
        """
        from llama_cpp_py_sync._diffusion import generate_diffusion

        return generate_diffusion(
            self, prompt, max_tokens=max_tokens, steps=steps, temperature=temperature,
            top_k=top_k, top_p=top_p, seed=seed, stop_sequences=stop_sequences,
            cancel_callback=cancel_callback, on_progress=on_progress,
            max_logits_bytes=max_logits_bytes, return_details=return_details,
            block_length=block_length,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.05,
        repeat_penalty: float = 1.1,
        repeat_last_n: int = 64,
        stop_sequences: list[str] | None = None,
        stream: bool = False,
        seed: int | None = None,
        grammar: str | None = None,
        grammar_root: str = "root",
        response_format: Any = None,
        cancel_callback: Callable[[], bool] | None = None,
    ) -> str | Iterator[str]:
        """
        Generate text completion for a prompt.

        Args:
            prompt: Input prompt text.
            max_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature (higher = more random).
            top_k: Top-k sampling parameter.
            top_p: Top-p (nucleus) sampling parameter.
            min_p: Min-p sampling parameter.
            repeat_penalty: Repetition penalty (passed to ``llama_sampler_init_penalties``).
            repeat_last_n: Token window for repetition penalty.
            stop_sequences: List of strings that stop generation.
            stream: If True, return an iterator yielding tokens.
            seed: RNG seed for the final ``dist`` sampler; ``None`` for non-deterministic.
            grammar: Optional GBNF grammar string applied during sampling.
            grammar_root: Root rule name for ``grammar``; defaults to ``"root"``.
            response_format: ``"text"``, ``"json_object"``, or an OpenAI-style
                JSON-schema mapping converted to a native GBNF grammar.

        Returns:
            Generated text (or iterator if stream=True).
        """
        generation_grammar, generation_grammar_root = resolve_grammar(
            grammar, grammar_root, response_format
        )
        self._clear_context_state()
        self._configure_generation_sampler(
            temperature,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            repeat_last_n,
            seed,
            generation_grammar,
            generation_grammar_root,
        )
        tokens = self.tokenize(prompt, add_special=True)
        if len(tokens) >= self._n_ctx:
            raise ValueError(f"Prompt too long: {len(tokens)} tokens exceeds context size {self._n_ctx}")
        self._set_abort_callback(cancel_callback)

        def _generate_tokens() -> Iterator[str]:
            try:
                n_past = self._eval_tokens(tokens, 0)
                yield from self._generate_from_n_past(
                    n_past, max_tokens, stop_sequences, cancel_callback
                )
            finally:
                self._set_abort_callback(None)

        if stream:
            return _generate_tokens()
        else:
            return "".join(_generate_tokens())

    def create_chat_completion(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.05,
        repeat_penalty: float = 1.1,
        repeat_last_n: int = 64,
        stop_sequences: list[str] | None = None,
        stream: bool = False,
        seed: int | None = None,
        multimodal_context: Any = None,
        grammar: str | None = None,
        grammar_root: str = "root",
        response_format: Any = None,
        cancel_callback: Callable[[], bool] | None = None,
        cache_key: str | None = None,
        on_stats: Callable[[dict[str, Any]], None] | None = None,
        prompt_transform: Callable[[str], str] | None = None,
    ) -> dict[str, Any] | Iterator[dict[str, Any]]:
        """Create a chat completion with ordered text/image content parts.

        Images are accepted only when ``multimodal_context`` is supplied; a
        failed multimodal request is never silently converted to text-only
        inference. ``grammar`` applies a native GBNF constraint, while
        ``response_format`` provides text/JSON/JSON-schema convenience forms.
        ``cache_key`` opts text requests into live, session-scoped token-prefix
        reuse. Omit it for an independent request. Calls must be serialized;
        changing the key or any intervening non-chat inference invalidates reuse.
        ``on_stats`` receives timings and token counts, never prompt content.
        ``prompt_transform`` lets a trusted caller apply its model-family prompt
        policy after the native chat template and before tokenization. The final
        transformed tokens own context sizing and live-prefix reuse.
        """
        generation_grammar, generation_grammar_root = resolve_grammar(
            grammar, grammar_root, response_format
        )
        if multimodal_context is not None and getattr(multimodal_context, "model", None) is not self:
            raise ValueError("multimodal_context belongs to a different Llama model")
        if cache_key is not None and (not isinstance(cache_key, str) or not cache_key):
            raise ValueError("cache_key must be a nonempty string or None")
        if cache_key is not None and multimodal_context is not None:
            raise ValueError("Live prefix reuse supports text chat only")
        if prompt_transform is not None and not callable(prompt_transform):
            raise ValueError("Prompt transforms require a callable")

        def _run() -> Iterator[str]:
            started = time.perf_counter()
            stats: dict[str, Any] = {"reused_tokens": 0, "prefilled_tokens": None,
                                     "cache_status": "disabled", "ttft_seconds": None,
                                     "prefill_seconds": None, "completed": False}
            try:
                prompt, images = self._format_chat_prompt(messages, multimodal_context)
                if prompt_transform is not None:
                    transformed = prompt_transform(prompt)
                    if not isinstance(transformed, str) or not transformed:
                        raise ValueError("Prompt transform must return nonempty text")
                    if multimodal_context is not None:
                        marker = multimodal_context.marker
                        if not marker or transformed.count(marker) != prompt.count(marker):
                            raise ValueError("Prompt transform must preserve image markers")
                    prompt = transformed
                self._set_abort_callback(cancel_callback)
                if multimodal_context is None:
                    tokens = self.tokenize(prompt, add_special=True)
                    if len(tokens) + max_tokens >= self._n_ctx:
                        raise ValueError(
                            "Chat request exceeds the model context window"
                        )
                    reused, status = self._prepare_chat_prefix(tokens, cache_key)
                    stats.update(input_tokens=len(tokens), reused_tokens=reused,
                                 prefilled_tokens=len(tokens)-reused, cache_status=status)
                else:
                    self._clear_context_state()
                self._configure_generation_sampler(
                    temperature, top_k, top_p, min_p, repeat_penalty,
                    repeat_last_n, seed, generation_grammar, generation_grammar_root,
                )
                prefill_started = time.perf_counter()
                if multimodal_context is None:
                    n_past = self._eval_tokens(tokens[reused:], reused)
                else:
                    with multimodal_context.tokenize_prompt(
                        prompt,
                        images,
                        cancel_callback=cancel_callback,
                    ) as tokenized:
                        # mtmd requests logits only on the last chunk. A vocabulary
                        # that drops the assistant suffix can leave only image
                        # embeddings, which cannot seed llama_sampler_sample.
                        if prompt.rsplit(multimodal_context.marker, 1)[-1].strip():
                            last = None
                            for chunk in tokenized:
                                last = chunk
                            if last is None or last.type != "text" or last.n_tokens == 0:
                                from llama_cpp_py_sync.multimodal import MultimodalError

                                raise MultimodalError("Tokenizer produced no final chat text tokens")
                        n_past = multimodal_context.evaluate_prompt(
                            tokenized, cancel_callback=cancel_callback
                        )
                if n_past + max_tokens >= self._n_ctx:
                    raise ValueError("Chat request exceeds the model context window")
                stats["prefill_seconds"] = time.perf_counter() - prefill_started
                for piece in self._generate_from_n_past(
                    n_past, max_tokens, stop_sequences, cancel_callback
                ):
                    if piece and stats["ttft_seconds"] is None:
                        stats["ttft_seconds"] = time.perf_counter() - started
                    yield piece
                if cancel_callback is not None and cancel_callback():
                    raise RuntimeError("Generation was cancelled")
                stats["completed"] = True
            finally:
                self._set_abort_callback(None)
                if not stats["completed"]:
                    self._clear_context_state()
                stats["total_seconds"] = time.perf_counter() - started
                if on_stats is not None:
                    on_stats(stats)

        if not stream:
            content = "".join(_run())
            return {
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            }

        def _stream() -> Iterator[dict[str, Any]]:
            first = True
            with closing(_run()) as pieces:
                for piece in pieces:
                    yield {
                        "object": "chat.completion.chunk",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant" if first else None,
                                    "content": piece,
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                    first = False
            yield {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }

        return _stream()

    def create_multimodal_chat_completion(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> Any:
        """Explicit alias for :meth:`create_chat_completion` with multimodal messages."""
        return self.create_chat_completion(messages, **kwargs)

    def describe_audio(self, audio, **generation_options) -> str | Iterator[str]:
        """Describe speech and other sounds with the loaded audio-language model.

        Accepts the generation/projector controls of ``_media.describe_media``;
        ``stream=True`` returns raw text pieces without ASR postprocessing.
        Task quality depends on the selected model and is not guaranteed by
        successful decoding. Input is local encoded audio, never a remote URL.
        """
        from ._media import describe_media
        return describe_media(self, audio, modality="audio", **generation_options)

    def describe_video(self, video, **generation_options) -> str | Iterator[str]:
        """Describe a bounded clip using native video templates and timestamps.

        ``fps`` selects the requested sampling rate, subject to upstream model
        configuration. ``ffmpeg_bin_dir`` may select an existing decoder folder.
        No decoder is downloaded, and the soundtrack is not analyzed.
        """
        from ._media import describe_media
        return describe_media(self, video, modality="video", **generation_options)

    def transcribe(
        self,
        audio: str | os.PathLike[str] | bytes | bytearray | memoryview,
        *,
        projector_path: str | os.PathLike[str] | None = None,
        discover_projector: bool = True,
        prompt: str | None = None,
        language: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: int | None = None,
        cancel_callback: Callable[[], bool] | None = None,
        projector_use_gpu: bool = True,
        projector_device: str | None = None,
        structured: bool = False,
    ) -> str | TranscriptionResult:
        """Transcribe audio and remove native ASR wrapper tokens from the text."""
        result: TranscriptionResult | None = None
        for current in self.transcribe_stream(
            audio,
            projector_path=projector_path,
            discover_projector=discover_projector,
            prompt=prompt,
            language=language,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            cancel_callback=cancel_callback,
            projector_use_gpu=projector_use_gpu,
            projector_device=projector_device,
        ):
            result = current
        if result is None:
            result = TranscriptionResult("")
        return result if structured else result.text

    def transcribe_stream(
        self,
        audio: str | os.PathLike[str] | bytes | bytearray | memoryview,
        *,
        projector_path: str | os.PathLike[str] | None = None,
        discover_projector: bool = True,
        prompt: str | None = None,
        language: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: int | None = None,
        cancel_callback: Callable[[], bool] | None = None,
        projector_use_gpu: bool = True,
        projector_device: str | None = None,
    ) -> Iterator[TranscriptionResult]:
        """Yield partial structured transcription results as text is decoded."""
        from llama_cpp_py_sync.multimodal import (
            MultimodalCancelledError,
        )

        if not isinstance(prompt, (str, type(None))):
            raise TypeError("prompt must be a string or None")
        if language is not None and (not isinstance(language, str) or not language.strip()):
            raise ValueError("language must be a non-empty string")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        requested_language = language.strip() if language else None
        request = prompt if prompt else "Transcribe the audio."
        if requested_language:
            request += f" (language: {requested_language})"
        self._clear_context_state()
        self._configure_generation_sampler(
            temperature, top_k, top_p, 0.0, 1.0, 0, seed
        )
        self._set_abort_callback(cancel_callback)
        try:
            context = self._get_multimodal_context(
                projector_path,
                discover_projector=discover_projector,
                use_gpu=projector_use_gpu,
                device=projector_device,
                warmup=True,
            )
            if not context.supports_audio:
                raise RuntimeError("The companion projector does not support audio transcription")
            formatted_prompt, _ = self._format_chat_prompt(
                [{"role": "user", "content": request + context.marker}],
                None,
            )
            with context.tokenize_audio_prompt(
                formatted_prompt,
                audio,
                cancel_callback=cancel_callback,
            ) as tokenized:
                n_past = context.evaluate_prompt(
                    tokenized, cancel_callback=cancel_callback
                )
            if n_past + max_tokens >= self._n_ctx:
                raise ValueError("Transcription request exceeds the model context window")
            generated = ""
            last: TranscriptionResult | None = None
            try:
                for piece in self._generate_from_n_past(
                    n_past, max_tokens, None, cancel_callback
                ):
                    generated += piece
                    text = _clean_asr_text(generated)
                    current = TranscriptionResult(
                        text=text,
                        partial=True,
                    )
                    if current != last:
                        last = current
                        if current.text:
                            yield current
                text = _clean_asr_text(generated)
                final = TranscriptionResult(text=text, partial=False)
                if final != last:
                    yield final
            except RuntimeError as exc:
                if cancel_callback is not None and cancel_callback():
                    raise MultimodalCancelledError("Audio transcription was cancelled") from exc
                raise
        finally:
            self._set_abort_callback(None)

    def generate_audio(
        self,
        text: str,
        *,
        projector_path: str | os.PathLike[str] | None = None,
        discover_projector: bool = True,
        language: str | None = None,
        speaker_reference: str | os.PathLike[str] | bytes | bytearray | memoryview | None = None,
        voice: str | None = None,
        top_k: int = 40,
        top_p: float = 0.95,
        temperature: float = 0.8,
        seed: int | None = None,
        max_frames: int = 512,
        output_format: str = "wav",
        cancel_callback: Callable[[], bool] | None = None,
        projector_use_gpu: bool = True,
        projector_device: str | None = None,
    ) -> GeneratedAudio:
        """Generate audio through upstream mtmd's in-process TTS helper."""
        from llama_cpp_py_sync.multimodal import (
            MultimodalCancelledError,
            ProjectorCompatibilityError,
        )

        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if language is not None and (not isinstance(language, str) or not language.strip()):
            raise ValueError("language must be a non-empty string")
        if voice is not None and (not isinstance(voice, str) or not voice.strip() or len(voice) > 128):
            raise ValueError("voice must be a bounded non-empty string")
        if voice is not None and speaker_reference is not None:
            raise ValueError("voice and speaker_reference cannot be used together")
        if top_k <= 0 or not 0.0 < top_p <= 1.0 or temperature < 0.0:
            raise ValueError("top_k, top_p, or temperature is outside its supported range")
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        fmt = output_format.strip().lower()
        if fmt not in {"wav", "pcm"}:
            raise ValueError("output_format must be 'wav' or 'pcm'")

        self._clear_context_state()
        self._configure_generation_sampler(temperature, top_k, top_p, 0.0, 1.0, 0, seed)
        self._set_abort_callback(cancel_callback)
        try:
            context = self._get_multimodal_context(
                projector_path,
                discover_projector=discover_projector,
                use_gpu=projector_use_gpu,
                device=projector_device,
            )
            info = context._lib.mtmd_gen_audio_get_info(context._ctx)
            if int(info.type) == 0:
                raise ProjectorCompatibilityError(
                    "The companion artifact does not support audio generation"
                )
            speaker_bitmap = context._ffi.NULL
            helper = context._ffi.NULL
            try:
                if speaker_reference is not None:
                    speaker_bitmap = context.create_audio_bitmap(speaker_reference)
                elif int(getattr(info, "n_voices", 0)) > 0:
                    if voice is None:
                        pointer = context._lib.mtmd_gen_audio_voice_name(context._ctx, 0)
                        if pointer != context._ffi.NULL:
                            voice = context._ffi.string(pointer).decode("utf-8")
                    if not voice:
                        raise ValueError("The audio model has no default voice")
                    speaker_bitmap = context._lib.mtmd_gen_audio_get_voice(context._ctx, voice.encode("utf-8"))
                    if speaker_bitmap == context._ffi.NULL:
                        raise ValueError("The selected audio voice is unavailable")
                from ._tts import prepare_prompt
                prepared_text = prepare_prompt(self, context, text, language, voice)
                helper = context._lib.mtmd_helper_gen_audio_init(self._ctx, context._ctx)
                if helper == context._ffi.NULL:
                    raise RuntimeError("Could not initialize native audio generation")
                prompt_bytes = prepared_text.encode("utf-8")
                prompt_buf = context._ffi.new("char[]", prompt_bytes)
                language_buf = (
                    context._ffi.NULL
                    if language is None
                    else context._ffi.new("char[]", language.strip().encode("utf-8"))
                )
                inp = context._ffi.new("struct mtmd_helper_gen_audio_inp *")
                inp[0] = context._lib.mtmd_helper_gen_audio_inp_default()
                inp.seq_id = 0
                inp.prompt = prompt_buf
                inp.prompt_len = len(prompt_bytes)
                inp.speaker_ref = speaker_bitmap
                inp.lang = language_buf
                inp.top_k = int(top_k)
                inp.top_p = float(top_p)
                inp.temp = float(temperature)
                inp.seed = 0xFFFFFFFF if seed is None else int(seed) & 0xFFFFFFFF
                inp.out_type = 1 if fmt == "wav" else 0
                if context._lib.mtmd_helper_gen_audio_set_input(helper, inp) != 0:
                    raise ValueError("Native audio generation rejected the requested options")
                while True:
                    if cancel_callback is not None and cancel_callback():
                        raise MultimodalCancelledError("Audio generation was cancelled")
                    remaining = int(
                        context._lib.mtmd_helper_gen_audio_step_prompt(helper, self._n_batch)
                    )
                    if remaining < 0:
                        raise RuntimeError("Native audio prompt processing failed")
                    if remaining == 0:
                        break

                sampled = self._sample_token()
                h_state = self._lib.llama_get_embeddings_ith(self._ctx, -1)
                if h_state == self._ffi.NULL:
                    raise RuntimeError("Native model did not provide an audio generation state")
                for _ in range(max_frames):
                    if cancel_callback is not None and cancel_callback():
                        raise MultimodalCancelledError("Audio generation was cancelled")
                    next_state = context._ffi.new("const float **")
                    stopped = context._ffi.new("bool *")
                    code = context._lib.mtmd_helper_gen_audio_step_gen(
                        helper, sampled, h_state, next_state, stopped
                    )
                    if code != 0:
                        raise RuntimeError("Native audio frame generation failed")
                    if bool(stopped[0]) or next_state[0] == context._ffi.NULL:
                        break
                    h_state = next_state[0]
                    sampled = self._sample_token()

                sample_rate = context._ffi.new("int32_t *")
                output = context._ffi.new("const char **")
                output_len = context._ffi.new("size_t *")
                n_samples = context._ffi.new("int64_t *")
                if context._lib.mtmd_helper_gen_audio_get_output(
                    helper, sample_rate, output, output_len, n_samples
                ) != 0:
                    raise RuntimeError("Native audio output encoding failed")
                data = bytes(context._ffi.buffer(output[0], int(output_len[0])))
                return GeneratedAudio(data, int(sample_rate[0]), fmt, int(n_samples[0]))
            finally:
                if helper != context._ffi.NULL:
                    context._lib.mtmd_helper_gen_audio_free(helper)
                if speaker_bitmap != context._ffi.NULL:
                    context._lib.mtmd_bitmap_free(speaker_bitmap)
        finally:
            self._set_abort_callback(None)

    def _embedding_dimension(self) -> int:
        if self.pooling_type == POOLING_TYPES["rank"]:
            fn = getattr(self._lib, "llama_model_n_cls_out", None)
            if fn is not None:
                return int(fn(self._model))
        return self.n_embd_out

    def _embedding_value(self, pointer: Any) -> list[float]:
        if pointer == self._ffi.NULL:
            raise RuntimeError("Native model did not return an embedding")
        return [float(pointer[i]) for i in range(self._embedding_dimension())]

    def _get_embeddings_raw_batch(
        self, texts: Sequence[str], *, per_token: bool = False
    ) -> list[Any]:
        if not self._embedding:
            raise RuntimeError("Model was not loaded with embedding=True")
        if not texts:
            return []
        if len(texts) > self.n_seq_max:
            raise ValueError(
                f"This context supports {self.n_seq_max} sequences; reload with "
                f"n_seq_max >= {len(texts)} for a native batched request."
            )
        if per_token and self.pooling_type != POOLING_TYPES["none"]:
            raise ValueError("per_token=True requires pooling_type='none' when loading the model")

        token_lists = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Each embedding input must be a string")
            tokens = self.tokenize(text, add_special=True)
            if not tokens:
                raise ValueError("Embedding input produced no tokens")
            if len(tokens) >= self._n_ctx:
                raise ValueError("Embedding input exceeds the model context window")
            token_lists.append(tokens)

        self._clear_context_state()
        values: list[Any] = [[] for _ in token_lists] if per_token else [None] * len(token_lists)
        positions = [0] * len(token_lists)
        capacity = max(1, int(self._n_batch))
        use_pooling = self.pooling_type != POOLING_TYPES["none"]
        has_encoder_fn = getattr(self._lib, "llama_model_has_encoder", None)
        use_encoder = has_encoder_fn is not None and bool(has_encoder_fn(self._model))

        while any(position < len(tokens) for position, tokens in zip(positions, token_lists)):
            active = [
                index
                for index, tokens in enumerate(token_lists)
                if positions[index] < len(tokens)
            ]
            spans: list[tuple[int, int, int]] = []
            remaining_capacity = capacity

            # Include one token from each sequence first, when possible, so a
            # normal request uses llama.cpp's multi-sequence batch path.
            for index in active:
                if remaining_capacity <= 0:
                    break
                spans.append((index, positions[index], 1))
                remaining_capacity -= 1

            cursor = 0
            while remaining_capacity > 0 and active:
                index = active[cursor % len(active)]
                start = positions[index]
                already = next((take for seq, pos, take in spans if seq == index and pos == start), 0)
                available = len(token_lists[index]) - start - already
                if available > 0:
                    take = min(available, remaining_capacity)
                    for span_index, (seq, pos, old_take) in enumerate(spans):
                        if seq == index and pos == start:
                            spans[span_index] = (seq, pos, old_take + take)
                            break
                    remaining_capacity -= take
                cursor += 1
                if cursor >= len(active) and all(
                    len(token_lists[index]) - positions[index] - next(
                        (take for seq, pos, take in spans if seq == index and pos == positions[index]), 0
                    ) <= 0
                    for index in active
                ):
                    break

            total = sum(take for _, _, take in spans)
            batch = self._lib.llama_batch_init(total, 0, max(1, self.n_seq_max))
            try:
                batch.n_tokens = total
                batch_index = 0
                output_indices: list[tuple[int, int, int]] = []
                for index, start, take in spans:
                    for local in range(take):
                        token_index = start + local
                        batch.token[batch_index] = token_lists[index][token_index]
                        batch.pos[batch_index] = token_index
                        batch.n_seq_id[batch_index] = 1
                        batch.seq_id[batch_index][0] = index
                        is_final = token_index + 1 == len(token_lists[index])
                        batch.logits[batch_index] = 1 if (per_token or is_final) else 0
                        if per_token or (not use_pooling and is_final) or (use_pooling and is_final):
                            output_indices.append((index, batch_index, token_index))
                        batch_index += 1

                evaluate = self._lib.llama_encode if use_encoder else self._lib.llama_decode
                result = evaluate(self._ctx, batch)
                if result != 0:
                    operation = "llama_encode" if use_encoder else "llama_decode"
                    raise RuntimeError(f"{operation} failed with code {result}")

                for index, input_index, token_index in output_indices:
                    is_final = token_index + 1 == len(token_lists[index])
                    if per_token:
                        values[index].append(self._embedding_value(
                            self._lib.llama_get_embeddings_ith(self._ctx, input_index)
                        ))
                    elif use_pooling and is_final:
                        pooled = self._lib.llama_get_embeddings_seq(self._ctx, index)
                        if pooled == self._ffi.NULL:
                            pooled = self._lib.llama_get_embeddings_ith(self._ctx, input_index)
                        values[index] = self._embedding_value(pooled)
                    elif not use_pooling and is_final:
                        values[index] = self._embedding_value(
                            self._lib.llama_get_embeddings_ith(self._ctx, input_index)
                        )
            finally:
                self._lib.llama_batch_free(batch)

            for index, start, take in spans:
                positions[index] = start + take

        if any(value is None or value == [] for value in values):
            raise RuntimeError("Native model did not return all requested embeddings")
        return values

    @staticmethod
    def _normalize_embedding_value(value: Any, mode: bool | int | str | None) -> Any:
        if mode is None:
            return value
        from llama_cpp_py_sync.embeddings import normalize_embedding

        if value and isinstance(value[0], (list, tuple)):
            return [Llama._normalize_embedding_value(row, mode) for row in value]
        return normalize_embedding(value, mode=mode)

    def get_embeddings(
        self,
        text: str,
        *,
        normalize: bool | int | str | None = None,
        per_token: bool = False,
    ) -> Any:
        """Get one pooled vector, or per-token vectors when requested."""
        value = self._get_embeddings_raw_batch([text], per_token=per_token)[0]
        return self._normalize_embedding_value(value, normalize)

    def _detect_prefix_lm(self) -> bool:
        """Read the model's declared attention contract without a name heuristic."""
        getter = getattr(self._lib, 'llama_model_meta_val_str', None)
        if not callable(getter):
            return False
        buffer = self._ffi.new('char[]', 32)
        for key, expected in ((b'general.architecture', b'hrm_text'),
                              (b'hrm_text.hrm.prefix_lm', b'true')):
            length = getter(self._model, key, buffer, 32)
            if type(length) is not int or not 0 < length < 32 or self._ffi.string(buffer) != expected:
                return False
        return True

    @property
    def is_prefix_lm(self) -> bool:
        """Whether this loaded model declares a bidirectional prompt."""
        return bool(getattr(self, '_prefix_lm', False))

    def prefill_prefix_tokens(
        self, token_ids: Sequence[int], *,
        cancel_callback: Callable[[], bool] | None = None,
    ) -> int:
        """Replace one decoder request with a complete bidirectional prefix.

        All prompt tokens must fit one physical batch. Subsequent answer
        tokens use ordinary causal decoding at the returned position. This
        clears prior context and invalidates token-prefix reuse; partial
        prefix replay, multi-sequence requests and embedding mode are rejected.
        Callers serialize context operations and own the native abort hook.
        """
        if not self._model or not self._ctx:
            raise RuntimeError("Model is closed")
        lib, ctx, ffi = self._lib, self._ctx, self._ffi
        required = ("llama_get_causal_attn", "llama_set_causal_attn", "llama_synchronize",
                    "llama_n_batch", "llama_n_ubatch", "llama_batch_init", "llama_batch_free",
                    "llama_decode")
        if not all(callable(getattr(lib, name, None)) for name in required):
            raise RuntimeError("Native complete-prefix evaluation is unavailable")
        tokens = tuple(token_ids)
        if (not tokens or len(tokens) > min(self.n_ctx, lib.llama_n_batch(ctx), lib.llama_n_ubatch(ctx))
                or any(type(token) is not int or not 0 <= token < self.n_vocab for token in tokens)):
            raise ValueError("Complete prefix must fit context and one physical batch")
        if self._embedding or self.n_seq_max != 1 or not lib.llama_get_causal_attn(ctx):
            raise ValueError("Prefix prefill requires one causal decoder sequence")
        if cancel_callback is not None and not callable(cancel_callback):
            raise ValueError("Cancellation callback must be callable")
        if cancel_callback is not None and cancel_callback():
            raise NativeDecodeError(2)
        batch = lib.llama_batch_init(len(tokens), 0, 1)
        touched, completed = False, False
        try:
            if any(getattr(batch, name) == ffi.NULL for name in
                   ("token", "pos", "n_seq_id", "seq_id", "logits")):
                raise RuntimeError("Native prefix batch allocation failed")
            batch.n_tokens = len(tokens)
            for index, token in enumerate(tokens):
                if batch.seq_id[index] == ffi.NULL:
                    raise RuntimeError("Native prefix sequence allocation failed")
                batch.token[index], batch.pos[index] = token, index
                batch.n_seq_id[index], batch.seq_id[index][0] = 1, 0
                batch.logits[index] = int(index + 1 == len(tokens))
            self._clear_context_state()
            touched = True
            lib.llama_set_causal_attn(ctx, False)
            try:
                result = lib.llama_decode(ctx, batch)
            finally:
                lib.llama_synchronize(ctx)
            if result != 0:
                raise NativeDecodeError(result)
            if cancel_callback is not None and cancel_callback():
                raise NativeDecodeError(2)
            completed = True
            return len(tokens)
        finally:
            try:
                if touched:
                    lib.llama_set_causal_attn(ctx, True)
                    if not completed:
                        self._clear_context_state()
            finally:
                lib.llama_batch_free(batch)

    def score_labels(
        self, prompt: str, label_token_ids: Sequence[int], *,
        images: Sequence[Any] = (), context: Any = None,
        cancel_callback: Callable[[], bool] | None = None,
    ) -> list[float]:
        """Read selected vocabulary logits at the last prompt position.

        For causal label-readout decision models, not joint span heads.
        An optional model-owned multimodal context evaluates image inputs using
        native mtmd positions. No sampling or answer-token generation occurs.
        The caller owns the native abort hook, as for span decision scoring;
        cancel_callback also checks preparation and media evaluation boundaries.
        Clears context before and after scoring; returns independent floats.
        """
        import math

        if not self._model or not self._ctx:
            raise RuntimeError("Model is closed")
        labels = tuple(label_token_ids)
        if (not isinstance(prompt, str) or not prompt or len(prompt) > 1_000_000
                or not 2 <= len(labels) <= 255
                or any(type(token) is not int or not 0 <= token < self.n_vocab for token in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError("Expected a nonempty prompt and distinct vocabulary labels")
        if self._embedding:
            raise ValueError("Label scoring requires logits, not embedding mode")
        if bool(images) != (context is not None) or (context is not None and context.model is not self):
            raise ValueError("Image labels require this model's multimodal context")
        if not callable(getattr(self._lib, "llama_get_logits_ith", None)):
            raise RuntimeError("Native vocabulary logits are unavailable")

        def check_cancelled():
            if cancel_callback is not None and cancel_callback():
                from llama_cpp_py_sync.multimodal import MultimodalCancelledError

                raise MultimodalCancelledError("Label scoring cancelled")

        check_cancelled()
        self._clear_context_state()
        try:
            if context is None:
                tokens = self.tokenize(prompt, add_special=False, parse_special=True)
                if not tokens or len(tokens) > self.n_ctx:
                    raise ValueError("Label prompt exceeds the model context window")
                self._eval_tokens(tokens, 0)
            else:
                with context.tokenize_prompt(prompt, images, add_special=False,
                        parse_special=True, cancel_callback=cancel_callback) as prepared:
                    chunks = list(prepared)
                    if (not chunks or chunks[-1].type != "text" or not chunks[-1].n_tokens
                            or sum(chunk.n_pos for chunk in chunks) > self.n_ctx):
                        raise ValueError("Label media needs final text within the context window")
                    context.evaluate_prompt(prepared, cancel_callback=cancel_callback)
            check_cancelled()
            pointer = self._lib.llama_get_logits_ith(self._ctx, -1)
            if pointer == self._ffi.NULL:
                raise RuntimeError("Native model returned no label logits")
            values = [float(pointer[token]) for token in labels]
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError("Native model returned invalid label logits")
            return values
        finally:
            self._clear_context_state()


    def get_embeddings_batch(
        self,
        texts: Sequence[str],
        *,
        normalize: bool | int | str | None = None,
        per_token: bool = False,
    ) -> list[Any]:
        """Get embeddings for multiple inputs in one native multi-sequence batch."""
        values = self._get_embeddings_raw_batch(texts, per_token=per_token)
        return [self._normalize_embedding_value(value, normalize) for value in values]

    def get_model_desc(self) -> str:
        """Get model description string."""
        buf = self._ffi.new("char[256]")
        self._lib.llama_model_desc(self._model, buf, 256)
        return self._ffi.string(buf).decode("utf-8")

    def get_model_size(self) -> int:
        """Get model size in bytes."""
        return self._lib.llama_model_size(self._model)

    def get_model_n_params(self) -> int:
        """Get number of model parameters."""
        return self._lib.llama_model_n_params(self._model)

    @staticmethod
    def print_system_info() -> str:
        """Print llama.cpp system info."""
        lib = get_lib()
        ffi = get_ffi()
        info = lib.llama_print_system_info()
        return ffi.string(info).decode("utf-8")
