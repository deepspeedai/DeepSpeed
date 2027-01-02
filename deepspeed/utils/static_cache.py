# Copyright (c) DeepSpeed Team
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""CUDA-graph-compatible static KV cache for hybrid engine rollout.

Derived from HuggingFace transformers ``StaticCache`` / ``StaticLayer``, but
with a critical difference: the write position is supplied externally via a
shared tensor instead of an internal ``cumulative_length`` counter.

Why this matters
----------------
Transformers' ``StaticLayer.update()`` maintains its own ``cumulative_length``
tensor that advances on every call.  During CUDA graph capture the captured
forward "freezes" this counter at whatever value it had at capture time.
On replay the counter does *not* advance, so subsequent KV writes go to the
wrong positions and the model silently produces incorrect logits.

Our ``DeepSpeedStaticCache`` instead reads the write position from a shared
tensor (``write_position``) that the caller updates in place between steps.
Because ``write_position`` is a real tensor at a fixed address, CUDA graph
replays read the current value each time. A graph binds the address it saw at
capture, so the caller (HybridEngineRollout) only needs another
``cache.set_write_position(pos)`` call when it swaps in a new position tensor;
``pos`` may be a scalar (the existing fixed-batch behavior) or one position per
cache row for continuous batching.
"""

import torch

from deepspeed.accelerator import get_accelerator


class DeepSpeedStaticLayer:
    """A single layer's static KV cache whose write position is externally set.

    Parameters
    ----------
    max_cache_len : int
        Maximum number of tokens the cache can hold (last dim size).
    """

    is_compileable = True
    is_sliding = False

    def __init__(self, max_cache_len: int):
        self.max_cache_len = max_cache_len
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.is_initialized = False
        self._write_position: torch.Tensor | None = None

    def set_write_position(self, pos: torch.Tensor):
        if not isinstance(pos, torch.Tensor) or pos.dim() not in (0, 1):
            raise ValueError("write position must be a scalar or a 1-D tensor")
        if pos.dtype not in (torch.int32, torch.int64):
            raise ValueError("write position must use an integer dtype")
        self._write_position = pos

    def lazy_initialization(self,
                            key_states: torch.Tensor,
                            value_states: torch.Tensor,
                            max_batch_size: int | None = None) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        num_heads = key_states.shape[1]
        if max_batch_size is None:
            max_batch_size = key_states.shape[0]
        self.max_batch_size = max_batch_size
        self.num_heads = num_heads
        self.k_head_dim = key_states.shape[-1]
        self.v_head_dim = value_states.shape[-1]

        self.keys = torch.zeros(
            (max_batch_size, num_heads, self.max_cache_len, self.k_head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.values = torch.zeros(
            (max_batch_size, num_heads, self.max_cache_len, self.v_head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        torch._dynamo.mark_static_address(self.keys)
        torch._dynamo.mark_static_address(self.values)
        self.is_initialized = True

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        # Under autocast, keys and values can arrive in different dtypes: rotary embeddings
        # promote bf16 key projections to fp32 while value projections stay bf16.
        key_states = key_states.to(self.dtype)
        value_states = value_states.to(self.dtype)

        kv_length = key_states.shape[-2]

        if self._write_position is not None and self._write_position.dim() == 1:
            if self._write_position.numel() < key_states.shape[0]:
                raise ValueError("per-row write positions must cover the active batch size")
            if kv_length != 1:
                raise ValueError("per-row write positions currently support one decode token at a time")
            cache_position = self._write_position[:key_states.shape[0]].to(self.device)
            is_capturing = get_accelerator().is_current_stream_capturing()
            if not is_capturing and ((cache_position < 0).any() or (cache_position >= self.max_cache_len).any()):
                raise ValueError("per-row write positions must be within the cache bounds")
            row_indices = torch.arange(key_states.shape[0], device=self.device)
            self.keys[row_indices, :, cache_position, :] = key_states[:, :, 0, :]
            self.values[row_indices, :, cache_position, :] = value_states[:, :, 0, :]
            active_batch_size = key_states.shape[0]
            return self.keys[:active_batch_size], self.values[:active_batch_size]

        if self._write_position is not None:
            cache_position = torch.arange(kv_length, device=self.device) + self._write_position.to(self.device)
        else:
            cache_position = torch.arange(kv_length, device=self.device)

        try:
            self.keys.index_copy_(2, cache_position, key_states)
            self.values.index_copy_(2, cache_position, value_states)
        except NotImplementedError:
            self.keys[:, :, cache_position] = key_states
            self.values[:, :, cache_position] = value_states

        return self.keys, self.values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        # Mirror HF StaticLayer exactly: static caches answer with the full
        # buffer width, which matches the full-width K/V that update()
        # returns (position-based sizes are the DynamicLayer formula).
        return self.max_cache_len, 0

    def get_query_offset(self) -> int | torch.Tensor:
        # Mask construction precedes the current KV write, unlike get_seq_length().
        if self._write_position is None:
            return 0
        return self._write_position

    def get_seq_length(self) -> int | torch.Tensor:
        # Transformers >= 5.20 cache protocol (#8852): the length counts the
        # slot the current query is writing, so it is one past the write
        # position; position/mask math must use get_query_offset() instead
        # (it returns the write position itself). Our decode paths pass
        # cache_position/position_ids explicitly, so this value never feeds
        # RoPE. Kept as a tensor expression: this is read inside captured
        # regions and must not sync.
        if not self.is_initialized:
            return 0
        if self._write_position is not None:
            return self._write_position + 1
        return 0

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    def memory_bytes(self) -> int:
        # Layers are allocated lazily from the first prefill, so an unused layer holds no memory yet.
        if not self.is_initialized:
            return 0
        return self.keys.nbytes + self.values.nbytes

    def reset(self) -> None:
        if self.is_initialized:
            self.keys.zero_()
            self.values.zero_()

    def _compact_rows(self, active_indices: torch.Tensor, count: int | None = None) -> None:
        """Compact only the row tensors; used by the multi-layer cache."""
        if not self.is_initialized:
            return
        if count is None:
            count = active_indices.numel()
        identity = torch.arange(count, device=active_indices.device, dtype=active_indices.dtype)
        if count and not torch.equal(active_indices, identity):
            keys = self.keys.index_select(0, active_indices).clone()
            values = self.values.index_select(0, active_indices).clone()
            self.keys[:count].copy_(keys)
            self.values[:count].copy_(values)
        # Clear retired rows so their stale KV cannot be observed after refill.
        if count < self.max_batch_size:
            self.keys[count:].zero_()
            self.values[count:].zero_()

    def _trim_left(self, count: int) -> None:
        """Shift the cache contents left while preserving tensor addresses."""
        if not self.is_initialized or count <= 0:
            return
        if count >= self.max_cache_len:
            self.reset()
            return
        self.keys[:, :, :-count].copy_(self.keys[:, :, count:].clone())
        self.values[:, :, :-count].copy_(self.values[:, :, count:].clone())
        self.keys[:, :, -count:].zero_()
        self.values[:, :, -count:].zero_()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self.is_initialized:
            self.keys = self.keys.index_select(0, beam_idx.to(self.keys.device))
            self.values = self.values.index_select(0, beam_idx.to(self.values.device))
            if self._write_position is not None and self._write_position.dim() == 1:
                self._write_position = self._write_position.index_select(0, beam_idx.to(self._write_position.device))


class DSStaticGDNSlot:
    """Pass-through cache slot for hybrid models' linear-attention layers.

    HF's ``LinearAttentionLayer`` is already cudagraph-safe by construction:
    static shapes, ``mark_static_address`` buffers, and in-place ``copy_``
    state updates (its own comments say "to preserve the static address for
    cudagraphs"). Duplicating that state management here would only drift;
    the graph path therefore binds and reuses the prefill cache's slot
    object directly - zero copies, and decode-time updates land in the very
    buffers the captured graph reads."""

    is_compileable = True
    supports_early_init = False

    def __init__(self, max_cache_len: int):
        self._slot = None
        self.max_cache_len = max_cache_len
        self._write_position: torch.Tensor | None = None

    def bind(self, hf_slot) -> None:
        """Adopt a prefill cache's linear-attention slot (by reference)."""
        self._slot = hf_slot

    def __getattr__(self, name):
        # Forward the HF slot API (conv_states, recurrent_states,
        # has_previous_state, update_*, ...) so the model's GDN modules see
        # the exact object semantics they were written against.
        slot = object.__getattribute__(self, "_slot")
        if slot is None:
            raise AttributeError(f"DSStaticGDNSlot not bound: {name}")
        return getattr(slot, name)

    def set_write_position(self, pos: torch.Tensor):
        self._write_position = pos  # tracked for symmetry; GDN state is position-free

    def get_seq_length(self) -> int:
        return 0

    def get_max_cache_shape(self) -> int:
        return 0

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return query_length, 0

    def reset(self) -> None:
        if self._slot is not None:
            self._slot.reset()

    def memory_bytes(self) -> int:
        return 0


class DeepSpeedStaticCache:
    supports_prepare_decode_replay = False
    supports_graph_metadata_hook = False
    supports_fused_decode_step = True

    # Mirrors HF StaticCache: static buffers answer mask builders with
    # full-width masks (is_compileable), which must match the full-width
    # K/V buffers update() returns; a position-truncated mask against a
    # full-width buffer crashes SDPA at decode.
    is_compileable = True
    """CUDA-graph-compatible static KV cache.

    Drop-in replacement for ``transformers.StaticCache`` in the graph-capture
    decode path of ``HybridEngineRollout``.  All layers share a single
    ``write_position`` tensor that the caller updates before each graph replay.

    Parameters
    ----------
    config : PreTrainedConfig
        HuggingFace model config (used to determine number of layers and head
        dimensions).
    batch_size : int
        Batch size for eager initialization.
    max_cache_len : int
        Maximum sequence length (prompt + generated tokens).
    device : torch.device | int | str | None
        Device for eager initialization.
    dtype : torch.dtype | None
        Dtype for eager initialization.
    """

    is_compileable = True

    def __init__(
        self,
        config,
        batch_size: int = 1,
        max_cache_len: int = 4096,
        device=None,
        dtype=None,
    ):
        self.config = config
        text_config = getattr(config, "text_config", config)
        num_layers = getattr(text_config, "num_hidden_layers", 1)
        # Hybrid families (e.g. qwen3_5) mix full_attention and
        # linear_attention blocks behind one decoder-layer list; mirror the
        # split so KV slots and GDN pass-through slots line up by index.
        layer_types = getattr(text_config, "layer_types", None) or ["full_attention"] * num_layers
        self._layers = [
            DSStaticGDNSlot(max_cache_len) if t == "linear_attention" else DeepSpeedStaticLayer(max_cache_len)
            for t in layer_types
        ]
        self._max_cache_len = max_cache_len
        self._write_position: torch.Tensor | None = None

        if dtype is not None and device is not None and batch_size > 0:
            num_heads = getattr(text_config, "num_key_value_heads", getattr(text_config, "num_attention_heads", 1))
            # head_dim is not always hidden_size // num_attention_heads, so prefer the config value
            head_dim = getattr(text_config, "head_dim", None) or (getattr(text_config, "hidden_size", 1) //
                                                                  getattr(text_config, "num_attention_heads", 1))
            self.early_initialization(batch_size, num_heads, head_dim, dtype, device)

    @property
    def layers(self):
        return self._layers

    def memory_bytes(self) -> int:
        """Return the bytes held by the layers' cache tensors."""
        return sum(layer.memory_bytes() for layer in self._layers)

    def set_write_position(self, pos: torch.Tensor):
        """Set the write position shared by all layers.

        Call this whenever the position tensor itself changes. A captured graph
        binds the tensor by reference, so in-place updates to a position tensor
        set before capture reach every replay without another call, while a new
        tensor needs one. A scalar tensor preserves the fixed-batch path; a
        vector supplies one decode position per cache row. The tensor is stored
        by reference, so in-place updates are immediately visible to all layers.
        """
        self._write_position = pos
        for layer in self._layers:
            layer.set_write_position(pos)

    def graph_signature_extra(self) -> tuple:
        """Return cache metadata that changes the captured graph signature."""
        return ()

    def prepare_decode_replay(self, state) -> None:
        """Optional backend planning immediately before a graph replay."""
        return None

    def update_graph_metadata(self, write_position: torch.Tensor) -> None:
        """Update device-resident cache metadata inside a captured graph."""
        return None

    def compact(self, active_indices: torch.Tensor) -> None:
        """Compact active rows after requests retire from a batch."""
        if not isinstance(active_indices, torch.Tensor) or active_indices.dim() != 1:
            raise ValueError("active_indices must be a 1-D tensor")
        # Hybrid caches mix KV layers with pass-through GDN slots; the GDN
        # slots keep no per-row KV rows (their state is position-free and
        # managed by HF), so compaction only touches the KV layers.
        kv_layers = [
            layer for layer in self._layers if not isinstance(layer, DSStaticGDNSlot) and layer.is_initialized
        ]
        if kv_layers:
            max_batch_size = kv_layers[0].max_batch_size
            target_device = kv_layers[0].keys.device
        elif self._write_position is not None and self._write_position.dim() == 1:
            max_batch_size = self._write_position.numel()
            target_device = self._write_position.device
        else:
            max_batch_size = None
            target_device = active_indices.device
        active_indices = active_indices.to(device=target_device, dtype=torch.long)
        if max_batch_size is not None:
            if active_indices.numel() > max_batch_size:
                raise ValueError("active_indices exceeds the cache batch size")
            if active_indices.numel() and ((active_indices < 0).any() or (active_indices >= max_batch_size).any()):
                raise ValueError("active_indices contains an out-of-range row")
        elif active_indices.numel() and (active_indices < 0).any():
            raise ValueError("active_indices contains an out-of-range row")
        if active_indices.unique().numel() != active_indices.numel():
            raise ValueError("active_indices must not contain duplicates")
        if max_batch_size is None:
            return
        for layer in kv_layers:
            layer._compact_rows(active_indices)
        if self._write_position is not None and self._write_position.dim() == 1:
            positions = self._write_position
            if positions.numel() != max_batch_size:
                raise ValueError("per-row write positions must match the cache batch size")
            position_indices = active_indices.to(positions.device)
            count = active_indices.numel()
            compacted = positions.index_select(0, position_indices).clone() if count else positions[:0]
            positions[:count].copy_(compacted)
            if count < positions.numel():
                positions[count:].fill_(-1)

    def trim_left(self, count: int) -> None:
        """Shift all cache layers left to reclaim an unused prefix span."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("trim count must be a non-negative integer")
        if count == 0:
            return
        for layer in self._layers:
            if not isinstance(layer, DSStaticGDNSlot):
                layer._trim_left(count)

    def _get_layer(self, layer_idx: int):
        if layer_idx < 0 or layer_idx >= len(self._layers):
            raise IndexError(f"layer_idx {layer_idx} out of range (cache has {len(self._layers)} layers)")
        return self._layers[layer_idx]

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer = self._get_layer(layer_idx)
        if isinstance(layer, DSStaticGDNSlot):
            raise TypeError("linear-attention slots manage conv/recurrent state, not key/value pairs")
        return layer.update(key_states, value_states, *args, **kwargs)

    def early_initialization(
        self,
        batch_size: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device,
    ):
        for layer in self._layers:
            if isinstance(layer, DSStaticGDNSlot):
                continue  # bound to the prefill cache's HF slot later
            fake_k = torch.zeros((batch_size, num_heads, 0, head_dim), dtype=dtype, device=device)
            fake_v = torch.zeros((batch_size, num_heads, 0, head_dim), dtype=dtype, device=device)
            layer.lazy_initialization(fake_k, fake_v)

    def _first_attention_idx(self) -> int | None:
        # HF convention (cache_utils): alternating caches answer container
        # length queries with attention-slot semantics; a linear-attention
        # slot never tracks sequence length.
        for idx, layer in enumerate(self._layers):
            if not isinstance(layer, DSStaticGDNSlot):
                return idx
        return None

    def get_seq_length(self, layer_idx: int = 0) -> int | torch.Tensor:
        if layer_idx < 0 or layer_idx >= len(self._layers):
            return 0
        if isinstance(self._layers[layer_idx], DSStaticGDNSlot):
            first = self._first_attention_idx()
            if first is None:
                return 0
            layer_idx = first
        length = self._layers[layer_idx].get_seq_length()
        if isinstance(length, torch.Tensor) and length.dim() == 1:
            if length.numel() == 0:
                return 0
            # Transformer decoder implementations use one scalar past length
            # to build the causal mask. Continuous batching keeps rows aligned
            # to a shared physical position, so the largest row is sufficient.
            return length.max().clamp_min(0)
        return length

    def update_recurrent_state(self, recurrent_state, layer_idx: int = 0, state_idx: int = 0):
        return self._get_layer(layer_idx).update_recurrent_state(recurrent_state, state_idx=state_idx)

    def update_conv_state(self, conv_state, layer_idx: int = 0, **kwargs):
        return self._get_layer(layer_idx).update_conv_state(conv_state, state_idx=0, **kwargs)

    def get_conv_state(self, layer_idx: int, state_idx: int = 0):
        """HF >= 5.19 GDN cache protocol bridge: the native (non-segKI)
        forward fetches conv/recurrent state through these top-level
        entries; pre-5.19 builds poke layer attributes directly, which the
        slot's attribute forwarding already serves."""
        layer = self._get_layer(layer_idx)
        return layer.conv_states[state_idx]

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0):
        layer = self._get_layer(layer_idx)
        return layer.recurrent_states[state_idx]

    def is_recording_past(self, layer_idx: int, state_idx: int = 0) -> bool:
        layer = self._get_layer(layer_idx)
        return layer.is_recording_past(state_idx) if hasattr(layer, "is_recording_past") else False

    def has_previous_state(self, layer_idx: int = 0, state_idx: int = 0) -> bool:
        # transformers cache protocol: GDN blocks ask the container whether a
        # previous recurrent state exists before reading it.
        if layer_idx < 0 or layer_idx >= len(self._layers):
            return False
        layer = self._layers[layer_idx]
        if isinstance(layer, DSStaticGDNSlot):
            return layer.has_previous_state[state_idx]
        return self.get_seq_length(layer_idx) > 0

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        if layer_idx < 0 or layer_idx >= len(self._layers):
            return self._max_cache_len
        if isinstance(self._layers[layer_idx], DSStaticGDNSlot):
            first = self._first_attention_idx()
            if first is None:
                return 0
            layer_idx = first
        return self._layers[layer_idx].get_max_cache_shape()

    def get_query_offset(self, layer_idx: int = 0) -> int | torch.Tensor:
        if layer_idx < 0 or layer_idx >= len(self._layers):
            return 0
        if isinstance(self._layers[layer_idx], DSStaticGDNSlot):
            first = self._first_attention_idx()
            if first is None:
                return 0
            layer_idx = first
        offset = self._layers[layer_idx].get_query_offset()
        if isinstance(offset, torch.Tensor) and offset.dim() == 1:
            if offset.numel() == 0:
                return 0
            # As with get_seq_length(), per-row masks handle validity below this shared frontier.
            return offset.max().clamp_min(0)
        return offset

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        # HF convention: mask builders sample shared masks with the default
        # layer_idx, which on hybrid models may land on a linear-attention
        # slot; redirect such queries to the first attention slot so the
        # shared mask gets attention-sized spans.
        if layer_idx < 0 or layer_idx >= len(self._layers):
            return query_length, 0
        if isinstance(self._layers[layer_idx], DSStaticGDNSlot):
            first = self._first_attention_idx()
            if first is None:
                return query_length, 0
            return self._layers[first].get_mask_sizes(query_length)
        return self._layers[layer_idx].get_mask_sizes(query_length)

    def reset(self):
        for layer in self._layers:
            layer.reset()

    def __len__(self):
        return len(self._layers)
