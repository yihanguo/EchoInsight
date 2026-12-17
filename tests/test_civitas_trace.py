"""No provider network access is needed for transcript integrity tests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from echoinsight.civitas.trace import CallLimit, CallLog, ReplayError


class Client:
    provider = "test"
    model_id = "m"
    api_key = "secret"

    def __init__(self):
        self.n = 0

    def generate(self, stage, instruction, payload):
        self.n += 1
        if payload.get("fail"):
            raise RuntimeError(self.api_key)
        return {"answer": self.n}


class CallTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "calls.jsonl"
        self.events = []
        self.emit = lambda name, **data: self.events.append((name, data))
        self.req = ("classify", "private instruction", {"text": "private source"})

    def record(self):
        return CallLog(Client(), "test", self.root, self.emit, record_calls=True)

    def replay(self, provider="test", model="m"):
        return CallLog(None, provider, self.root, self.emit, mode="replay",
                       previous=self.root, model_id=model)

    def test_private_file_and_metadata(self):
        live = self.record()
        live.generate(*self.req)
        with self.assertRaises(RuntimeError):
            live.generate("classify", "test", {"fail": True})
        raw = self.log.read_text()
        self.assertNotIn("secret", raw + str(self.events))
        self.assertNotIn("private", str(self.events))
        self.assertIn("private source", raw)
        self.assertEqual(self.log.stat().st_mode & 0o077, 0)
        self.assertEqual(len(raw.splitlines()), 1)
        self.assertEqual(live.stats["failures"], 1)
        self.assertEqual(self.events[-1][1]["status"], "error")

    def test_offline_replay_rejects_any_unrecorded_request(self):
        live = self.record()
        live.generate(*self.req)
        live.generate(*self.req)
        replay = self.replay()
        for args in [("validate", *self.req[1:]), ("classify", "different", self.req[2]),
                     (*self.req[:2], {"text": "new"})]:
            with self.assertRaises(ReplayError):
                replay.generate(*args)
        self.assertEqual(replay.generate(*self.req), {"answer": 1})
        self.assertEqual(replay.generate(*self.req), {"answer": 2})
        with self.assertRaises(ReplayError):
            replay.generate(*self.req)
        self.assertEqual(replay.stats["api_calls"], 0)
        self.assertEqual(replay.stats["cache_hits"], 2)

    def test_corrupt_or_wrong_route(self):
        self.record().generate(*self.req)
        for provider, model in [("other", "m"), ("test", "other")]:
            with self.assertRaises(ReplayError):
                self.replay(provider, model)
        raw = json.loads(self.log.read_text())
        raw["response"]["answer"] = 123
        self.log.write_text(json.dumps(raw) + "\n")
        with self.assertRaises(ReplayError):
            self.replay()

    def test_resume_after_torn_line_and_enforce_budget(self):
        self.record().generate(*self.req)
        with self.log.open("ab") as stream:
            stream.write(b'{"request":')
        with self.assertRaises(ReplayError):
            self.replay()
        fresh = self.root / "fresh"
        fresh.mkdir()
        resumed = CallLog(Client(), "test", fresh, self.emit, previous=self.root, mode="resume",
                          max_calls=1, record_calls=True)
        resumed.generate(*self.req)
        resumed.generate("validate", "instruction", {})
        with self.assertRaises(CallLimit):
            resumed.generate("expand", "instruction", {})
        self.assertEqual(resumed.stats, dict(logical_calls=3, api_calls=1, cache_hits=1, failures=1))
        self.assertEqual(len((fresh / "calls.jsonl").read_text().splitlines()), 2)

    def test_opt_in_and_no_automatic_fallback(self):
        live = CallLog(Client(), "test", self.root, self.emit)
        live.generate(*self.req)
        self.assertFalse(self.log.exists())
        with self.assertRaises(ReplayError):
            self.replay()
        with self.assertRaises(ValueError):
            CallLog(None, "test", self.root, self.emit)
        with self.assertRaises(ValueError):
            CallLog(Client(), "test", self.root, self.emit, previous=self.root, mode="replay")
