"""Karl 2026-11-14, the config's "undeclared_tool_calls": "call" - a `<tool_call>` in the answer for a tool the request
did not declare, written in exactly the template's form, goes out as a call with its name as the model wrote it, so the
client answers "unknown tool" and the model tries again (with "text", the default, it went back as text and the turn
ended).  Off, and wherever it does not apply: everything as before.  No GPU: the parser alone, then the server over the
mock engine."""
from __future__ import annotations

import inspect
import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import frontend  # noqa: E402
from serve.frontend import CALL_END, CALL_START, ChatTemplate, OutputParser, strict_call_end  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve, undeclared_tool_calls_setting  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [{"name": "pwsh", "parameters": {"properties": {"command": {"type": "string"}}}},
         {"name": "search", "parameters": {"properties": {"q": {"type": "string"}}}},
         {"name": "functions.exec", "parameters": {"properties": {"input": {"type": "string"}}}}]
PLACEHOLDER = CALL_START + "\n<function=pwash_placeholder>\n</function>\n" + CALL_END      # the 11-14 answer
SEARCH = CALL_START + "\n<function=search>\n<parameter=q>\n2+2\n</parameter>\n</function>\n" + CALL_END
FENCE = "`" * 3


def block(name, params=()):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params)
    return f"{CALL_START}\n<function={name}>\n{body}</function>\n{CALL_END}"


def parser(on=True, tools=TOOLS, thinking=False, recover=True):
    p = OutputParser(thinking=thinking, tools=tools, stream_tools=True, recover=recover, declared_only=True)
    p.undeclared_calls = on
    return p


def pieces(text, width):
    return [text[k:k + width] for k in range(0, len(text), width)] if width else [text]


def run(text, width=0, on=True, tools=TOOLS, reason=None, thinking=False, recover=True):
    """-> (events, parser): `text` fed whole (`width` 0) or that many characters at a time, then finish(reason)."""
    p = parser(on, tools, thinking, recover)
    evs = []
    for piece in pieces(text, width):
        evs += p.feed(piece)
    evs += p.finish(reason)
    return evs, p


def view(evs):
    """What a client sees: the text of each kind joined, and the calls in order (name, arguments)."""
    out = {"content": "", "reasoning": "", "calls": []}
    for ev in evs:
        if ev.kind in ("content", "reasoning"):
            out[ev.kind] += ev.text
        elif ev.kind == "tool_call":
            out["calls"].append((ev.call.name, ev.call.arguments))
        else:
            assert ev.kind in ("tool_start", "tool_args"), ev.kind     # never the private "_undeclared"
    return out


def counts(p):
    return p.unread, p.unread_names, len(p.notes), p.rescued, p.refused


WIDTHS = (0, 1, 2, 3, 5, 7, 11)
# the reviewer's cut-turn cases (11-14): newlines after the block, a fence inside a value, a declared call after it
AFTER = ["\nmore", "\n\nmore", "\n" + SEARCH + "\nmore", "\n<function=search>\n<parameter=q>\nx\n</parameter>\n</function>\n",
         "\n" + FENCE + "\nquoted " + SEARCH + "\n" + FENCE + "\nend", "\n" + CALL_START + "\n<function=ghost>\nhello\n"]
HELD = ["Run.\n" + PLACEHOLDER, "Run.\n" + block("ghost", [("code", FENCE + "py\nx = 1")]),
        "Run.\n" + block("ghost", [("v", "a <tool_call> b")]), PLACEHOLDER + block("ghost")]


class Parser(unittest.TestCase):
    RECOVER = True        # the server's default ("tool_call_recovery"); ParserRecoveryOff: P028x's false

    def run_(self, text, width=0, **kw):
        return run(text, width, recover=self.RECOVER, **kw)

    def test_the_11_14_answer_is_a_call_with_its_name_as_written(self):
        for width in WIDTHS:
            with self.subTest(width=width):
                evs, p = self.run_("I'll run it.\n" + PLACEHOLDER, width)
                self.assertEqual(view(evs), {"content": "I'll run it.", "reasoning": "",
                                             "calls": [("pwash_placeholder", {})]})
                self.assertEqual((p.undeclared, p.undeclared_names, p.unread), (1, ["pwash_placeholder"], 0))

    def test_off_is_what_it_was(self):
        evs, p = self.run_("I'll run it.\n" + PLACEHOLDER, on=False)
        self.assertEqual(view(evs), {"content": "I'll run it.\n" + PLACEHOLDER, "reasoning": "", "calls": []})
        self.assertEqual((p.unread, p.unread_names, p.undeclared), (1, ["pwash_placeholder"], 0))

    def test_names_are_never_mapped_to_a_declared_tool(self):
        for name in ("tools=glob", "Pwsh", "pwsh_", "read_file", "functions.exec2", "a" * 128):
            with self.subTest(name=name):
                evs, _ = self.run_(block(name, [("command", "ls")]))
                self.assertEqual(view(evs)["calls"], [(name, {"command": "ls"})])
        evs, _ = self.run_(block("functions=exec", [("input", "1")]))         # an alias the server already reads (#3556)
        self.assertEqual(view(evs)["calls"], [("functions.exec", {"input": "1"})])

    def test_values_are_the_strings_the_model_wrote(self):
        """No schema to read them by: a number, JSON, NaN stay the text they are (the next prompt writes them back
        the same, and no client gets a NaN in its JSON)."""
        params = [("url", "https://example.com/a?b=1"), ("n", "3"), ("e", "1e3"), ("x", "NaN"), ("o", '{"a": [1, 2]}'),
                  ("text", "line one\n</parameter> inside\nline three")]
        evs, p = self.run_(block("fetch_url", params))
        self.assertEqual(view(evs)["calls"], [("fetch_url", dict(params))])
        json.loads(json.dumps(view(evs)["calls"][0][1], allow_nan=False))
        self.assertEqual(p.notes, [])

    def test_the_same_events_as_a_declared_call(self):
        """Before, after and between: an undeclared call in the template's form reads like a declared one."""
        for text in ("Checking.\n\n{c}\n\nDone.", "{c}{c}", "{c}\n" + SEARCH + "\nafter", "x {c}", "{c}"):
            for width in WIDTHS:
                with self.subTest(text=text, width=width):
                    got = view(self.run_(text.format(c=block("ghost", [("q", "two plus two")])), width)[0])
                    want = view(self.run_(text.format(c=block("search", [("q", "two plus two")])), width)[0])
                    want["calls"] = [("ghost", a) if n == "search" and k < text.count("{c}") else (n, a)
                                     for k, (n, a) in enumerate(want["calls"])]
                    self.assertEqual(got, want)

    def test_not_the_template_form_is_text_as_before(self):
        cases = {
            "</function> left out": f"{CALL_START}\n<function=ghost>\n<parameter=a>\n1\n</parameter>\n{CALL_END}",
            "text between parameters": f"{CALL_START}\n<function=ghost>\nhello\n<parameter=a>\n1\n</parameter>\n</function>\n{CALL_END}",
            "text before </tool_call>": f"{CALL_START}\n<function=ghost>\n</function>\nmore\n{CALL_END}",
            "two functions in one wrapper": f"{CALL_START}\n<function=ghost>\n</function>\n<function=ghost2>\n</function>\n{CALL_END}",
            "no </tool_call> at the end": f"{CALL_START}\n<function=ghost>\n</function>",
            "a parameter never closed": f"{CALL_START}\n<function=ghost>\n<parameter=a>\n1\n</function>\n{CALL_END}",
            "a parameter name with a space": f"{CALL_START}\n<function=ghost>\n<parameter=a b>\n1\n</parameter>\n</function>\n{CALL_END}",
            "a name with a space": f"{CALL_START}\n<function=gh ost>\n</function>\n{CALL_END}",
            "a name too long": block("a" * 129),
            "a name on its own line": f"{CALL_START}\n<function=\nghost>\n</function>\n{CALL_END}",
            "quoted in a code fence": "Like this:\n" + FENCE + "\n" + block("ghost") + "\n" + FENCE + "\nok",
            "quoted in inline code": "Write `" + block("ghost") + "` to call it.",
            "prose naming the tag": f"I'd use a {CALL_START} block for that.",
            "a declared call after it": f"{CALL_START}\n<function=ghost>\n<parameter=a>\n1\n{SEARCH}",
        }
        for label, text in cases.items():
            for width in WIDTHS:
                with self.subTest(case=label, width=width):
                    for tail in ("", "\nThe rest."):
                        got, p = self.run_(text + tail, width)
                        want, q = self.run_(text + tail, width, on=False)
                        self.assertEqual(view(got), view(want))
                        self.assertEqual((counts(p), p.undeclared), (counts(q), 0))

    def test_a_cut_cancelled_or_failed_turn_is_exactly_what_it_was(self):
        """The parser as it was before the block reads the rest without the switch: same text, same counts."""
        for reason in ("length", "cancel", "error", "timeout"):
            for held in HELD:
                for after in AFTER:
                    for width in (0, 1, 3, 7):
                        with self.subTest(reason=reason, held=held, after=after, width=width):
                            got, p = self.run_(held + after, width, reason=reason)
                            want, q = self.run_(held + after, width, on=False, reason=reason)
                            self.assertEqual(view(got), view(want))
                            self.assertEqual((counts(p), p.undeclared), (counts(q), 0))

    def test_abort_sends_what_the_parser_without_it_had_sent(self):
        """An engine error (no finish): abort() gives the events a parser without the switch had sent by then."""
        for held in HELD:
            for after in AFTER:
                for width in (0, 1, 3):
                    with self.subTest(held=held, after=after, width=width):
                        on, off = parser(recover=self.RECOVER), parser(False, recover=self.RECOVER)
                        got = [e for x in pieces(held + after, width) for e in on.feed(x)] + on.abort()
                        want = [e for x in pieces(held + after, width) for e in off.feed(x)]
                        self.assertEqual(view(got), view(want))
                        self.assertEqual(counts(on), counts(off))
        self.assertEqual(parser(recover=self.RECOVER).abort(), [])

    def test_a_block_that_is_not_one_is_let_go_before_the_next_tag(self):
        """Prose where a tag must come decides it at once: the text is not held until a `>` or the turn's end."""
        for text in (f"{CALL_START}\n<function=ghost>\nhello world", f"{CALL_START}\n<function=ghost>\n</function>\nx",
                     f"{CALL_START}\n<function=ghost>\n<parameter=a b"):
            for width in (0, 1, 3):
                with self.subTest(text=text, width=width):
                    on, off = parser(recover=self.RECOVER), parser(False, recover=self.RECOVER)
                    got = view([e for x in pieces(text, width) for e in on.feed(x)])
                    want = view([e for x in pieces(text, width) for e in off.feed(x)])
                    self.assertEqual(got, want)
                    self.assertTrue(on.state != "ucall" and on.usnap is None)

    def test_streamed_is_whole_where_the_reviews_fuzz_found_it_was_not(self):
        """11-14 re-check: a held call and a block that is not one in the same delta; a block that is not one read again
        in the pieces it came in (the parser's hold of a bare `<function=` depends on them)."""
        texts = [CALL_START + "<function=ghost><parameter=q>v</parameter></function>" + CALL_END + "\n" + CALL_START +
                 "\n<function=ghost>\nhello\n" + CALL_START + "\n<function=gh ost>\n</function>\n" + CALL_END,
                 block("ghost", [("q", "v")])[:-len(CALL_END)] + "  <function=search>\n<parameter=q>\nz\n</parameter>\n"
                 "</function>\n</function>\n" + FENCE + "\n",
                 block("ghost", [("q", "v")])[:-len(CALL_END)] + "  <function=search>\n<parameter=q>\nz\n</parameter>\n"
                 "</function>\n" + CALL_START + "<function=ghost><parameter=q>v</parameter></function>" + CALL_END]
        for text in texts:
            for width in (1, 2, 3, 5, 9):
                with self.subTest(text=text, width=width):
                    # a stop: streamed = whole wherever that holds without the switch (at width 5 it does not for the
                    # last two: the parser's own bare-opener hold, before 11-14)
                    off_ok = view(self.run_(text, width, on=False)[0]) == view(self.run_(text, on=False)[0])
                    if off_ok:
                        self.assertEqual(view(self.run_(text, width)[0]), view(self.run_(text)[0]))
                    # cut: exactly what the parser without the switch gives, in the same pieces
                    self.assertEqual(view(self.run_(text, width, reason="length")[0]),
                                     view(self.run_(text, width, on=False, reason="length")[0]))

    def test_a_block_inside_one_that_is_not_a_call(self):
        """11-14 re-review: block 2 starts while block 1 (not a call) is read again; a cut turn and abort give the
        text the parser without the switch gives, and deep nesting reads without recursion."""
        text = ("Run.\n" + CALL_START + "\n<function=g1>\n<parameter=a>\n" + CALL_START + "\n<function=g2>\n</function>\n"
                + CALL_END + "\nmore text\n</parameter>\n</function>\nzz end")
        for width in (0, 1, 3, 7):
            for reason in ("length", "cancel"):
                with self.subTest(width=width, reason=reason):
                    self.assertEqual(view(self.run_(text, width, reason=reason)[0]),
                                     view(self.run_(text, width, on=False, reason=reason)[0]))
            with self.subTest(width=width, abort=True):
                on, off = parser(recover=self.RECOVER), parser(False, recover=self.RECOVER)
                got = [e for x in pieces(text, width) for e in on.feed(x)] + on.abort()
                self.assertEqual(view(got), view([e for x in pieces(text, width) for e in off.feed(x)]))
        deep = 100              # nested blocks read again one inside the other: a queue, not recursion (the limit
        nested = ("".join(CALL_START + f"\n<function=g{k}>\n<parameter=a>\n" for k in range(deep)) + "v\n"
                  + "".join("</parameter>\n</function>\nzz\n" for _ in range(deep)))
        limit = sys.getrecursionlimit()                         # below goes well under 100 levels of it)
        sys.setrecursionlimit(len(inspect.stack()) + 60)
        try:
            got = view(self.run_(nested, 50)[0])
        finally:
            sys.setrecursionlimit(limit)
        self.assertEqual(got, view(self.run_(nested, 50, on=False)[0]))

    def test_an_answer_that_only_comes_out_at_the_end(self):
        """11-14 second re-review: a code fence held around the reasoning's end lets the answer out only in finish();
        a cut turn is still exactly what it was, a stop still sends the call."""
        text = "think\n" + FENCE + "\n</think>\nans\n" + PLACEHOLDER + "\n\nmore"
        for width in (0, 1, 3, 7):
            for reason in ("length", "cancel"):
                with self.subTest(width=width, reason=reason):
                    got, p = self.run_(text, width, reason=reason, thinking=True)
                    want, q = self.run_(text, width, on=False, reason=reason, thinking=True)
                    self.assertEqual(view(got), view(want))
                    self.assertEqual(counts(p), counts(q))
            with self.subTest(width=width, reason="stop"):
                self.assertEqual(view(self.run_(text, width, thinking=True)[0])["calls"], [("pwash_placeholder", {})])

    def test_events_after_it_wait_for_the_end_in_order(self):
        p = parser(recover=self.RECOVER)
        first = p.feed("A\n" + PLACEHOLDER + "\nB " + SEARCH)
        self.assertEqual(view(first)["content"], "A")
        self.assertFalse(p.clean)                             # something is held: no forced opening, no wrap-up here
        self.assertEqual(view(p.feed(" C")), {"content": "", "reasoning": "", "calls": []})
        v = view(p.finish("stop"))
        self.assertEqual(v["calls"], [("pwash_placeholder", {}), ("search", {"q": "2+2"})])
        self.assertEqual(v["content"], "B  C")

    def test_no_tools_or_inside_the_thinking_stays_as_before(self):
        for kw in ({"tools": None}, {"tools": []}, {"thinking": True}):
            for text in ("Let me see. " + PLACEHOLDER, "Let me see.\n" + PLACEHOLDER, PLACEHOLDER):
                with self.subTest(text=text, **{k: str(v) for k, v in kw.items()}):
                    if kw.get("thinking"):
                        text += "\n</think>\n\nok"
                    self.assertEqual(view(self.run_(text, **kw)[0]), view(self.run_(text, on=False, **kw)[0]))

    def test_strict_call_end(self):
        whole = "\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>tail"
        self.assertEqual(strict_call_end(whole), len(whole) - len("tail"))
        for k in range(len(whole) - len("tail")):              # every prefix may still become one
            self.assertEqual(strict_call_end(whole[:k]), -1, whole[:k])
        for bad in ("x", "\n<function=a b>", "\n<function=a>\nzz", "\n<function=a>\n</function>\nx",
                    "\n<function=a>\n<parameter=x>\n1\n</parameter>\n</tool_call>"):
            self.assertEqual(strict_call_end(bad), -2, bad)
        resumed, pos = -1, 0                                    # the resumable walk gives the same answer
        for k in range(1, len(whole) + 1):
            resumed, pos, _ = frontend.strict_walk(whole[:k], pos)
            if resumed != -1:
                break
        self.assertEqual(resumed, len(whole) - len("tail"))


class ParserRecoveryOff(Parser):
    RECOVER = False       # P028x.json: "tool_call_recovery": false


class Setting(unittest.TestCase):
    def test_values(self):
        self.assertFalse(undeclared_tool_calls_setting({}))
        self.assertFalse(undeclared_tool_calls_setting({"undeclared_tool_calls": "text"}))
        self.assertTrue(undeclared_tool_calls_setting({"undeclared_tool_calls": "call"}))
        for bad in (True, "on", None, 1):
            with self.subTest(value=bad), self.assertRaises(SystemExit):
                undeclared_tool_calls_setting({"undeclared_tool_calls": bad})


class Recording(MockEngine):
    def __init__(self, tok, script, fail_after=None):
        super().__init__(tok, script)
        self.prompts, self.fail_after = [], fail_after

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(self.tok.decode(list(ids)))
        for k, t in enumerate(super().generate(ids, max_new, sampling, cancel, embeddings)):
            if self.fail_after is not None and k == self.fail_after:
                raise ValueError("ERR test: the engine failed")
            yield t


class Routes(unittest.TestCase):
    """The three APIs: a call (finish_reason / stop_reason as for any call), no rejected marker, /metrics counts it."""
    OPENAI_TOOLS = [{"type": "function", "function": {"name": "pwsh", "description": "run PowerShell",
                                                      "parameters": {"type": "object",
                                                                     "properties": {"command": {"type": "string"}}}}}]

    def start(self, on=True, answer=PLACEHOLDER, recover=True, fail_after=None):
        self.tok = ByteTokenizer()
        self.engine = Recording(self.tok, "</think>\n\n" + answer, fail_after)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.undeclared_tool_calls = on
        self.svc.tool_call_recovery = recover
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
            return json.loads(raw) if not body.get("stream") else raw

    def chat(self, stream=False, messages=None, **extra):
        body = {"model": "m", "max_tokens": 400, "stream": stream, "tools": self.OPENAI_TOOLS,
                "messages": messages or [{"role": "user", "content": "list the files"}], **extra}
        b = self.post("/v1/chat/completions", body)
        if not stream:
            c = b["choices"][0]
            calls = [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in c["message"].get("tool_calls") or []]
            return c["finish_reason"], calls, b.get("strata_rejected_tool_calls"), c["message"].get("content") or ""
        names, args, finish, rejected, content = {}, {}, None, None, ""
        for line in b.splitlines():
            if not line.startswith("data: {"):
                continue
            c = json.loads(line[6:])
            rejected = c.get("strata_rejected_tool_calls") or rejected
            d = c["choices"][0]["delta"]
            content += d.get("content") or ""
            for t in d.get("tool_calls") or []:
                names.setdefault(t["index"], t["function"].get("name"))
                args[t["index"]] = args.get(t["index"], "") + t["function"].get("arguments", "")
            finish = c["choices"][0]["finish_reason"] or finish
        return finish, [(names[i], json.loads(args[i])) for i in sorted(names)], rejected, content

    def test_chat_completions(self):
        for recover in (True, False):
            self.start(recover=recover)
            for stream in (False, True):
                with self.subTest(recover=recover, stream=stream):
                    finish, calls, rejected, content = self.chat(stream)
                    self.assertEqual((finish, calls, rejected), ("tool_calls", [("pwash_placeholder", {})], None))
                    self.assertNotIn("<tool_call>", content)
            self.assertEqual(self.svc.totals.get("tool_calls_undeclared"), 2)
            self.assertEqual(self.svc.totals.get("tool_calls_unread", 0), 0)
            self.httpd.shutdown()

    def test_off_no_tools_and_stop_strings_are_as_before(self):
        rejected = [{"name": "pwash_placeholder", "reason": "undeclared"}]
        self.start(on=False)
        self.assertEqual(self.chat()[:3], ("stop", [], rejected))
        self.httpd.shutdown()
        self.start(answer="A\n" + PLACEHOLDER + "\nB STOP more")
        self.assertEqual(self.chat(tools=[])[:2], ("stop", []))
        self.assertEqual(self.chat(tool_choice="none")[:2], ("stop", []))
        for stream in (False, True):
            with self.subTest(stream=stream):        # a stop string: nothing held, the stop where it was
                finish, calls, got, content = self.chat(stream, stop=["STOP"])
                self.assertEqual((finish, calls, got), ("stop", [], rejected))
                self.assertEqual(content, "A\n" + PLACEHOLDER + "\nB ")

    def test_where_the_switch_stays_off(self):
        """A forced tool_choice, stop strings, the server's own tool loop (run_with_mcp), another parser class."""
        self.start()
        seen = []
        real = OutputParser.finish

        def finish(p, reason=None):
            seen.append(p.undeclared_calls)
            return real(p, reason)
        with mock.patch.object(OutputParser, "finish", finish):
            for extra, want in (({}, True), ({"tool_choice": "required"}, False), ({"stop": ["X"]}, False),
                                ({"tool_choice": "auto"}, True)):
                with self.subTest(**{k: str(v) for k, v in extra.items()}):
                    seen.clear()
                    self.chat(**extra)
                    self.assertEqual(seen[:1], [want])
            seen.clear()
            ids = self.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n", parse_special=True)
            tools = [{"name": "pwsh", "parameters": {"properties": {}}}]
            events = list(self.svc.run(ids, True, tools, 400, {}, threading.Event(), declared_only=True, undeclared_ok=False))
            self.assertEqual(seen, [False])
            self.assertFalse([x for k, x in events if k == "event" and x.kind == "tool_call"])

        class Other(OutputParser):
            pass
        self.svc.parser_cls = Other
        self.assertEqual(self.chat()[:2], ("stop", []))

    def test_an_engine_error_sends_the_held_text_first(self):
        answer = "A\n" + PLACEHOLDER + "\nB and more"
        cut = len("</think>\n\n" + answer) - 4
        got = {}
        for on in (False, True):
            self.start(on=on, answer=answer, fail_after=cut)
            raw = self.post("/v1/chat/completions", {"model": "m", "max_tokens": 400, "stream": True, "tools": self.OPENAI_TOOLS,
                                                     "messages": [{"role": "user", "content": "go"}]})
            chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
            got[on] = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("content") or "" for c in chunks)
            self.assertTrue(any("error" in c for c in chunks), raw)
            self.httpd.shutdown()
        self.assertEqual(got[True], got[False])
        self.assertIn(PLACEHOLDER, got[True])

    def test_anthropic(self):
        self.start()
        body = {"model": "m", "max_tokens": 400, "messages": [{"role": "user", "content": "list the files"}],
                "tools": [{"name": "pwsh", "description": "run", "input_schema": {"type": "object", "properties": {}}}]}
        msg = self.post("/v1/messages", body)
        self.assertEqual(msg["stop_reason"], "tool_use")
        self.assertEqual([(c["name"], c["input"]) for c in msg["content"] if c["type"] == "tool_use"],
                         [("pwash_placeholder", {})])
        self.assertNotIn("strata_rejected_tool_calls", msg)
        raw = self.post("/v1/messages", {**body, "stream": True})
        data = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        starts = [d["content_block"] for d in data if d.get("type") == "content_block_start"]
        self.assertEqual([(b["type"], b.get("name")) for b in starts if b["type"] == "tool_use"], [("tool_use", "pwash_placeholder")])
        self.assertEqual([d["delta"]["stop_reason"] for d in data if d.get("type") == "message_delta"], ["tool_use"])

    def test_responses(self):
        self.start()
        body = {"model": "m", "input": "list the files",
                "tools": [{"type": "function", "name": "pwsh", "description": "run",
                           "parameters": {"type": "object", "properties": {}}}]}
        r = self.post("/v1/responses", body)
        self.assertEqual([(o["name"], json.loads(o["arguments"])) for o in r["output"] if o["type"] == "function_call"],
                         [("pwash_placeholder", {})])
        raw = self.post("/v1/responses", {**body, "stream": True})
        done = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        items = [d["item"] for d in done if d.get("type") == "response.output_item.done"]
        self.assertEqual([i["name"] for i in items if i["type"] == "function_call"], ["pwash_placeholder"])

    def test_the_next_prompt_holds_the_call_as_the_model_wrote_it(self):
        """The client's answer ("unknown tool") comes back with the call; the template writes the call in the same
        form the model wrote, so the conversation's start is the same text (the chat cache keeps it)."""
        for answer, call in ((PLACEHOLDER, {"name": "pwash_placeholder", "arguments": "{}"}),
                             (block("fetch_url", [("url", "https://example.com"), ("n", "1e3")]),
                              {"name": "fetch_url", "arguments": json.dumps({"url": "https://example.com", "n": "1e3"})})):
            with self.subTest(name=call["name"]):
                self.start(answer=answer)
                self.assertEqual(self.chat()[1], [(call["name"], json.loads(call["arguments"]))])
                msgs = [{"role": "user", "content": "list the files"},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                                                                              "function": call}]},
                        {"role": "tool", "tool_call_id": "call_1", "content": f'Error: unknown tool "{call["name"]}"'}]
                self.chat(messages=msgs)
                self.assertIn(answer, self.engine.prompts[-1])
                self.httpd.shutdown()


if __name__ == "__main__":
    unittest.main()
