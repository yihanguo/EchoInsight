"""Trace logical model calls separately from HTTP attempts and optional private transcripts."""
from __future__ import annotations

from collections import defaultdict, deque
import hashlib
from pathlib import Path
import time

from .providers import _json, _parse


class CallLimit(RuntimeError):
    """No further live calls are permitted in this run."""


class ReplayError(ValueError):
    """The stored calls cannot reproduce the requested execution."""


def _digest(obj):
    return hashlib.sha256(_json(obj).encode()).hexdigest()


class CallLog:
    """Single-run client. Each stored occurrence can be consumed only once."""

    def __init__(self, client, provider, directory: Path, emit, *, mode="live",
                 previous: Path | None = None, record_calls=False, max_calls=None, model_id=None):
        if mode not in ("live", "replay", "resume") or (mode == "live") != (previous is None):
            raise ValueError("Select live or supply a previous run for replay/resume")
        if (mode == "replay") != (client is None):
            raise ValueError("Only offline replay runs without an API client")
        if max_calls is not None and (type(max_calls) is not int or max_calls < 0):
            raise ValueError("max_calls must be a nonnegative integer")
        self.model_id = model_id if client is None else client.model_id
        if not self.model_id or not provider or getattr(client, "provider", provider) != provider:
            raise ValueError("Expected the resolved provider and model")
        self.client, self.provider, self.mode = client, provider, mode
        self.emit, self.max_calls = emit, max_calls
        self.stats = dict(logical_calls=0, api_calls=0, cache_hits=0, failures=0)
        self._offsets = defaultdict(deque)
        if previous is not None:
            self._source = Path(previous) / "calls.jsonl"
            self._index()
        self._output = None
        if record_calls:
            self._output = Path(directory) / "calls.jsonl"
            self._output.touch(mode=0o600, exist_ok=False)

    def _read(self, raw):
        try:
            log = _parse(raw)
            checksum = log.pop("sha256")
            req = log["request"]
            if (_digest(log) != checksum or not isinstance(log["response"], dict)
                    or req["model"] != self.model_id or req["provider"] != self.provider):
                raise ValueError()
            return _digest(req), log["response"]
        except (KeyError, ValueError, TypeError, RecursionError):
            raise ReplayError("Damaged transcript or mismatched provider/model") from None

    def _index(self):
        # Store offsets only. Large reports can produce thousands of long prompts.
        if not self._source.is_file():
            raise ReplayError("Previous run requires --record-calls")
        with self._source.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    return
                if not line.endswith(b"\n"):
                    if self.mode == "resume":
                        self.emit("call.partial_tail", offset=offset)
                        return
                    raise ReplayError("Incomplete final call")
                key, _ = self._read(line)
                self._offsets[key].append(offset)

    def generate(self, stage, instruction, payload):
        request = dict(provider=self.provider, model=self.model_id, stage=stage,
                       instruction=instruction, payload=payload)
        key = _digest(request)
        self.stats["logical_calls"] += 1
        meta = dict(call_no=self.stats["logical_calls"], mode=self.mode, stage=stage,
                    request_sha256=key)
        start = time.monotonic()
        self.emit("call.start", **meta)
        status = "error"
        try:
            if self._offsets.get(key):
                with self._source.open("rb") as stream:
                    stream.seek(self._offsets[key].popleft())
                    stored_key, reply = self._read(stream.readline())
                if stored_key != key:
                    raise ReplayError("Previous transcript changed")
                self.stats["cache_hits"] += 1
                source = "cache"
            elif self.mode == "replay":
                raise ReplayError("No matching recorded call")
            else:
                if self.max_calls is not None and self.stats["api_calls"] >= self.max_calls:
                    raise CallLimit("Live call budget exhausted")
                self.stats["api_calls"] += 1
                reply = self.client.generate(stage, instruction, payload)
                if not isinstance(reply, dict):
                    raise ValueError("Model must return a JSON object")
                source = "api"
            meta["response_sha256"] = _digest(reply)
            if self._output:
                # No headers, credentials, transport envelopes or exception messages.
                record = dict(request=request, response=reply)
                record["sha256"] = _digest(record)
                with self._output.open("a", encoding="utf-8") as stream:
                    stream.write(_json(record) + "\n")
            status = source
            return reply
        except Exception as exc:
            self.stats["failures"] += 1
            meta["error_type"] = type(exc).__name__
            raise
        finally:
            self.emit("call.finish", **meta, status=status,
                      elapsed_ms=round((time.monotonic() - start) * 1000))
