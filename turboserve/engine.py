"""Single-owner FIFO scheduler for full-attention Qwen2 causal language models."""

from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from itertools import islice
from numbers import Integral
from typing import Any, Iterable, TypedDict

import torch
import torch.nn.functional as F
from transformers import DynamicCache


class TokenEvent(TypedDict):
    request_id: str
    token_id: int
    finished: bool
    finish_reason: str | None


ForwardResult = tuple["_Batch | None", dict[str, Any], list[TokenEvent]]


class QueueFull(RuntimeError):
    """All pending request slots are in use."""


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class _Request:
    request_id: str
    prompt: tuple[int, ...]
    limit: int
    generated: int = 0
    last_token: int | None = None

    @property
    def cached_length(self) -> int:
        # Each forward emits a token that will only enter the cache next step.
        return len(self.prompt) + self.generated - 1


@dataclass
class _Batch:
    rows: list[_Request]
    cache: DynamicCache

    def select(self, indices: list[int]) -> "_Batch | None":
        if not indices:
            return None
        if len(indices) == len(self.rows):
            return self
        rows = [self.rows[i] for i in indices]
        width = max(row.cached_length for row in rows)
        selected = torch.tensor(indices, dtype=torch.long)

        def compact(tensor: torch.Tensor) -> torch.Tensor:
            return tensor[:, :, -width:, :].index_select(0, selected)

        return _Batch(rows, DynamicCache((compact(k), compact(v)) for k, v in self.cache))


def _merge(existing: _Batch | None, arrivals: _Batch | None) -> _Batch | None:
    """Right-align valid KV positions across two independently computed batches."""
    if existing is None:
        return arrivals
    if arrivals is None:
        return existing
    width = max(existing.cache.get_seq_length(), arrivals.cache.get_seq_length())

    def stack(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        def align(tensor: torch.Tensor) -> torch.Tensor:
            padding = width - tensor.shape[-2]
            return F.pad(tensor, (0, 0, padding, 0)) if padding else tensor

        return torch.cat([align(left), align(right)], dim=0)

    layers = (
        (stack(k1, k2), stack(v1, v2))
        for (k1, v1), (k2, v2) in zip(existing.cache, arrivals.cache, strict=True)
    )
    return _Batch(existing.rows + arrivals.rows, DynamicCache(layers))


@dataclass
class _Pending:
    row: _Request
    offset: int
    cache: DynamicCache | None


class Engine:
    """Drive with submit/step/cancel on one thread. Step emits one token per row.

    The queue limit counts waiting requests. The batch limit separately bounds
    resident rows. Fixed cohorts drain completely before another admission.
    Finished outputs belong to the caller. Only a bounded trace stays here.
    """

    def __init__(
        self,
        model: Any,
        *,
        max_batch_size: int = 4,
        max_queue_size: int = 64,
        max_context_tokens: int = 1024,
        stop_ids: Iterable[int] = (),
        policy: str = "continuous",
        trace_capacity: int = 4096,
        prefill_chunk_size: int | None = None,
    ) -> None:
        self.max_batch_size = _integer(max_batch_size, "max_batch_size", 1)
        self.max_queue_size = _integer(max_queue_size, "max_queue_size", 1)
        self.max_context_tokens = _integer(max_context_tokens, "max_context_tokens", 1)
        if policy not in ("fixed", "continuous"):
            raise ValueError("policy must be 'fixed' or 'continuous'")
        if model.config.model_type != "qwen2" or any(
            kind != "full_attention" for kind in model.config.layer_types
        ):
            raise ValueError("TurboServe supports full-attention Qwen2 models")
        if model.device.type != "cpu":
            raise ValueError("TurboServe requires a CPU model")
        self.max_context_tokens = min(self.max_context_tokens, model.config.max_position_embeddings)
        self.model = model.eval()
        self.policy = policy
        self.stop_ids = frozenset(stop_ids)
        self.prefill_chunk_size = (
            _integer(prefill_chunk_size, "prefill_chunk_size", 1)
            if prefill_chunk_size is not None
            else None
        )
        self._pending: _Pending | None = None
        self._queue: OrderedDict[str, _Request] = OrderedDict()
        self._active: _Batch | None = None
        self._trace: deque[dict[str, Any]] = deque(
            maxlen=_integer(trace_capacity, "trace_capacity", 0)
        )
        self._seq = 0
        self._tick = 0

    @property
    def trace(self) -> list[dict[str, Any]]:
        return list(self._trace)

    @property
    def active_count(self) -> int:
        return (len(self._active.rows) if self._active else 0) + int(self._pending is not None)

    @property
    def queued_count(self) -> int:
        return len(self._queue)

    @property
    def has_work(self) -> bool:
        return bool(self._active or self._pending or self._queue)

    @property
    def request_states(self) -> list[dict[str, Any]]:
        """Request metadata at a step boundary; excludes prompt and output text."""
        states = [
            dict(
                request_id=row.request_id,
                state="queued",
                generated=row.generated,
                limit=row.limit,
                prompt_tokens=len(row.prompt),
            )
            for row in self._queue.values()
        ]
        if self._active:
            states.extend(
                dict(
                    request_id=row.request_id,
                    state="decoding",
                    generated=row.generated,
                    limit=row.limit,
                    prompt_tokens=len(row.prompt),
                )
                for row in self._active.rows
            )
        if self._pending:
            row = self._pending.row
            states.append(
                dict(
                    request_id=row.request_id,
                    state="prefilling",
                    generated=row.generated,
                    limit=row.limit,
                    prompt_tokens=len(row.prompt),
                )
            )
        return states

    @property
    def cache_stats(self) -> dict[str, int]:
        """Resident dense KV tensor payload, measured between forward passes."""
        batch = self._active
        pending = self._pending
        extra = dict(cached_tokens=0, allocated_token_slots=0, kv_bytes=0)
        if pending is not None and pending.cache is not None:
            extra = dict(
                cached_tokens=pending.offset,
                allocated_token_slots=pending.offset,
                kv_bytes=sum(
                    t.numel() * t.element_size() for layer in pending.cache for t in layer
                ),
            )
        if batch is None:
            return extra
        stats = dict(
            cached_tokens=sum(row.cached_length for row in batch.rows),
            allocated_token_slots=len(batch.rows) * batch.cache.get_seq_length(),
            kv_bytes=sum(t.numel() * t.element_size() for layer in batch.cache for t in layer),
        )

        return {key: value + extra[key] for key, value in stats.items()}

    def _record(self, name: str, **data: Any) -> None:
        self._seq += 1
        self._trace.append(dict(seq=self._seq, tick=self._tick, event=name, **data))

    def submit(
        self, request_id: str, input_ids: Iterable[int] | torch.Tensor, max_new_tokens: int
    ) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")
        if (
            request_id in self._queue
            or (self._pending and self._pending.row.request_id == request_id)
            or (self._active and any(row.request_id == request_id for row in self._active.rows))
        ):
            raise ValueError(f"request_id already in use: {request_id}")
        limit = _integer(max_new_tokens, "max_new_tokens", 1)
        if isinstance(input_ids, torch.Tensor):
            if input_ids.ndim != 1:
                raise ValueError("input_ids must be one-dimensional")
            input_ids = input_ids.tolist()
        ids = tuple(_integer(token, "token ID", 0) for token in input_ids)
        if not ids or any(token >= self.model.config.vocab_size for token in ids):
            raise ValueError("prompt must contain valid vocabulary IDs")
        if len(ids) + limit > self.max_context_tokens:
            raise ValueError(f"prompt and output exceed context limit of {self.max_context_tokens}")
        if len(self._queue) >= self.max_queue_size:
            raise QueueFull("request queue is full")
        self._queue[request_id] = _Request(request_id, ids, limit)
        self._record(
            "submitted", request_id=request_id, prompt_tokens=len(ids), max_new_tokens=limit
        )

    def cancel(self, request_id: str) -> bool:
        if request_id in self._queue:
            del self._queue[request_id]
        elif self._pending and self._pending.row.request_id == request_id:
            self._pending = None
        elif self._active:
            indices = [i for i, row in enumerate(self._active.rows) if row.request_id != request_id]
            if len(indices) == len(self._active.rows):
                return False
            self._active = self._active.select(indices)
        else:
            return False
        self._record("cancelled", request_id=request_id)
        return True

    def _prefill(self, rows: list[_Request]) -> ForwardResult:
        width = max(len(row.prompt) for row in rows)
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, -len(row.prompt) :] = torch.tensor(row.prompt)
            mask[i, -len(row.prompt) :] = 1
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        return self._forward(rows, ids, mask, positions, None, "prefill")

    def _decode(self, batch: _Batch) -> ForwardResult:
        width = batch.cache.get_seq_length()
        lengths = torch.tensor([row.cached_length for row in batch.rows]).unsqueeze(1)
        ids = torch.tensor([row.last_token for row in batch.rows]).unsqueeze(1)
        # Previous KV rows end at the same physical position. RoPE positions
        # follow each request's unpadded history, including after admissions.
        mask = (torch.arange(width + 1) >= width - lengths).long()
        # DynamicCache mutates its layer references. A shallow wrapper keeps the
        # original tensors intact if this forward or a subsequent admission fails.
        return self._forward(
            batch.rows, ids, mask, lengths, DynamicCache(iter(batch.cache)), "decode"
        )

    def _forward(
        self,
        rows: list[_Request],
        ids: torch.Tensor,
        mask: torch.Tensor,
        positions: torch.Tensor,
        cache: DynamicCache | None,
        phase: str,
    ) -> ForwardResult:
        cache_width = cache.get_seq_length() if cache is not None else 0
        out = self.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        tokens = out.logits[:, -1].argmax(-1).tolist()
        advanced: list[_Request] = []
        keep: list[int] = []
        events: list[TokenEvent] = []
        for row, token in zip(rows, tokens, strict=True):
            row = replace(row, generated=row.generated + 1, last_token=token)
            reason = None
            if token in self.stop_ids:
                reason = "eos"
            elif row.generated >= row.limit:
                reason = "length"
            if reason is None:
                keep.append(len(advanced))
            advanced.append(row)
            events.append(
                dict(
                    request_id=row.request_id,
                    token_id=token,
                    finished=reason is not None,
                    finish_reason=reason,
                )
            )
        summary = dict(
            phase=phase,
            request_ids=[row.request_id for row in rows],
            batch_size=len(rows),
            input_width=ids.shape[1],
            cache_width=cache_width,
        )
        survivors = _Batch(advanced, out.past_key_values).select(keep)
        return survivors, summary, events

    def _chunk(self, pending: _Pending) -> tuple[_Pending | None, ForwardResult]:
        assert self.prefill_chunk_size is not None
        row = pending.row
        end = min(len(row.prompt), pending.offset + self.prefill_chunk_size)
        ids = torch.tensor([row.prompt[pending.offset : end]], dtype=torch.long)
        mask = torch.ones((1, end), dtype=torch.long)
        positions = torch.arange(pending.offset, end).unsqueeze(0)
        cache = DynamicCache(iter(pending.cache)) if pending.cache is not None else None
        if end == len(row.prompt):
            return None, self._forward([row], ids, mask, positions, cache, "prefill")
        out = self.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        summary = dict(
            phase="prefill_chunk",
            request_ids=[row.request_id],
            batch_size=1,
            input_width=end - pending.offset,
            cache_width=pending.offset,
        )
        return _Pending(row, end, out.past_key_values), (None, summary, [])

    @torch.inference_mode()
    def step(self) -> list[TokenEvent]:
        if not self.has_work:
            return []
        capacity = self.max_batch_size - self.active_count
        if self.policy == "fixed" and (self._active or self._pending):
            capacity = 0
        if self.prefill_chunk_size is not None:
            capacity = min(capacity, 1) if self._pending is None else 0
        admissions = list(islice(self._queue.values(), capacity))

        # Build the whole next state before releasing queue entries. A failed
        # model call leaves this step retryable, including the prior KV tensors.
        decoded = self._decode(self._active) if self._active else None
        pending = self._pending
        if self.prefill_chunk_size is not None:
            if admissions:
                pending = _Pending(admissions[0], 0, None)
            pending, prefilled = self._chunk(pending) if pending else (None, None)
        else:
            prefilled = self._prefill(admissions) if admissions else None
        active = _merge(decoded[0] if decoded else None, prefilled[0] if prefilled else None)
        self._tick += 1
        self._active = active
        self._pending = pending
        for row in admissions:
            del self._queue[row.request_id]
            self._record("admitted", request_id=row.request_id)
        emitted: list[TokenEvent] = []
        for result in (decoded, prefilled):
            if result is None:
                continue
            _, summary, events = result
            self._record("batch", **summary)
            for event in events:
                self._record("token", **event)
                if event["finished"]:
                    self._record(
                        "finished",
                        request_id=event["request_id"],
                        finish_reason=event["finish_reason"],
                    )
            emitted.extend(events)
        return emitted
