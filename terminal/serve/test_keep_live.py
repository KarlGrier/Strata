"""(local, 2026-10-21; r25 port onto v0.2.15's hold) keep=1: a one-shot call (strata_checkpoint false, GEN ckpt=0) under a
thinking budget keeps each pass's live session for the server's own next pass, so the wrap-up continues from it.

Upstream's hold (test_thinking_hold.py) ends the first pass exactly where the wrap-up goes on, but the engine drops the
live session of a ckpt=0 request at its end (live_ok = ... && req_ckpt), so without keep=1 a one-shot call's wrap-up
read the prompt and the whole thinking again (8080, phase 4: 31 of 32 continuations, ~11 s each).  The stub below is
test_thinking_hold's WindowEngine plus the engine's ckpt=0 rule: no checkpoint, and no live session unless keep=1."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import REASONING_WRAP_UP, StrataEngine  # noqa: E402
from serve.test_thinking_hold import HoldCase, WindowEngine  # noqa: E402


class OneShotEngine(WindowEngine):
    """WindowEngine with the engine's ckpt=0 rule: a one-shot request takes no checkpoint and leaves no live session,
    unless keep=1 keeps it for the server's own continuation."""

    def __init__(self, tok, **kw):
        super().__init__(tok, **kw)
        self.key_lines: list[list[str]] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        keys = StrataEngine.sampling_keys(sampling or {}).split()
        self.key_lines.append(keys)
        n_ckpt = len(self.checkpoints)
        try:
            yield from super().generate(ids, max_new, sampling, cancel, embeddings)
        finally:
            if "ckpt=0" in keys:
                del self.checkpoints[n_ckpt:]
                if "keep=1" not in keys:
                    self.live = []


class KeepLiveCase(HoldCase):
    def start(self, **kw):
        super().start(**kw)
        self.engine.__class__ = OneShotEngine
        self.engine.key_lines = []


class KeepLive(KeepLiveCase):
    def test_a_one_shot_budget_call_continues_from_the_live_session(self):
        self.start()
        got = self.chat(reasoning_budget_tokens=20, strata_checkpoint=False)
        self.assertEqual(got, self.expected(20))
        passes = self.engine.passes
        self.assertEqual(len(passes), 2)
        self.assertEqual((passes[0]["sent"], passes[0]["finish"]), (20, "hold"))
        wrap = len(self.tok.encode(REASONING_WRAP_UP, parse_special=True))
        self.assertEqual(passes[1]["reused"], passes[0]["prompt"] + 20 - 1)
        self.assertEqual(passes[1]["read"], 1 + wrap)
        for keys in self.engine.key_lines:   # every pass of the one-shot budget call
            self.assertIn("ckpt=0", keys)
            self.assertIn("keep=1", keys)

    def test_the_stub_rereads_without_keep(self):
        """The case keep=1 exists for: the same one-shot call, with the server's keep switched off, reads again."""
        self.start()
        real = StrataEngine.sampling_keys

        def without_keep(sampling):
            return real({k: v for k, v in (sampling or {}).items() if k != "_strata_keep_live"})
        StrataEngine.sampling_keys = staticmethod(without_keep)
        self.addCleanup(setattr, StrataEngine, "sampling_keys", staticmethod(real))
        got = self.chat(reasoning_budget_tokens=20, strata_checkpoint=False)
        self.assertEqual(got, self.expected(20))
        wrap = len(self.tok.encode(REASONING_WRAP_UP, parse_special=True))
        self.assertGreater(self.engine.passes[1]["read"], 20 + wrap)

    def test_no_one_shot_no_keep(self):
        self.start()
        self.chat(reasoning_budget_tokens=20)
        for keys in self.engine.key_lines:
            self.assertNotIn("keep=1", keys)

    def test_no_budget_no_keep(self):
        self.start()
        self.chat(strata_checkpoint=False)
        self.assertEqual(len(self.engine.passes), 1)
        self.assertIn("ckpt=0", self.engine.key_lines[0])
        self.assertNotIn("keep=1", self.engine.key_lines[0])

    def test_a_clients_keep_field_is_dropped(self):
        self.start()
        self.chat(strata_checkpoint=False, _strata_keep_live=True)
        self.assertNotIn("keep=1", self.engine.key_lines[0])


class KeepKey(unittest.TestCase):
    def keys(self, **sampling):
        return StrataEngine.sampling_keys(sampling).split()

    def test_keep_rides_only_with_ckpt0_and_only_the_servers_true(self):
        self.assertIn("keep=1", self.keys(temperature=0, strata_checkpoint=False, _strata_keep_live=True))
        for absent in ({"strata_checkpoint": False}, {"_strata_keep_live": True},
                       {"strata_checkpoint": True, "_strata_keep_live": True},
                       {"strata_checkpoint": False, "_strata_keep_live": 1},
                       {"strata_checkpoint": False, "_strata_keep_live": "yes"}):
            self.assertNotIn("keep=1", self.keys(**absent), absent)


if __name__ == "__main__":
    unittest.main()
