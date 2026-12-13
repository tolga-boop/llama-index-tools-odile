import hashlib
import inspect
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

# The core dependency is optional in this offline test environment.
try:
    from llama_index.core.tools.tool_spec.base import BaseToolSpec
    HAS_CORE = True
except ModuleNotFoundError as exc:
    if exc.name not in {"llama_index.core", "llama_index.core.tools", "llama_index.core.tools.tool_spec", "llama_index.core.tools.tool_spec.base"}:
        raise
    HAS_CORE = False
    for name in ("llama_index.core", "llama_index.core.tools", "llama_index.core.tools.tool_spec", "llama_index.core.tools.tool_spec.base"):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    sys.modules["llama_index.core.tools.tool_spec.base"].BaseToolSpec = type("BaseToolSpec", (), {})

import llama_index.tools.odile as package
from llama_index.tools.odile import OdileDirectClient, OdileDirectToolSpec, OdileError

# The catalog ships inside the package: the hosted server's own text and inputs for /mcp/direct.
SCHEMAS = json.loads(Path(package.__file__).with_name("direct-tools.json").read_text(encoding="utf-8"))
DEFAULT = ["find_business_agent", "send_to_business", "get_replies", "reply_to_business", "call_business",
           "get_call_result", "answer_call_question", "get_direct_usage", "get_direct_payment", "get_m2m_network"]
EXTRA = ["open_request", "get_request", "claim_request", "cancel_request", "check_reply_status", "reach_business"]
REACH = dict(number="+15615550123", need="Please call me about a leaking tap.", caller_name="Ana Diaz",
             callback_number="+15615550199", on_behalf_consent=True, message_id="reach-8f2")
BOOK = dict(biz="harbor", skill="book", data={"slot": "noon", "meta": {"z": None, "a": "café"}})


class Recorder:
    def __init__(self):
        self.sent = []

    def call(self, name, arguments):
        self.sent.append((name, arguments))
        return arguments


class ClientTests(unittest.TestCase):
    def test_envelope_and_headers(self):
        for key in (None, "test-key"):
            with self.subTest(key=key):
                seen = []
                client = OdileDirectClient(base_url="https://example.test/mcp", api_key=key,
                                           fetch=lambda request: (seen.append(request) or (200, b'{"jsonrpc":"2.0","id":1,"result":{"content":[]}}')))
                client.call("find_business_agent", {"number": "+12345678901"})
                request = seen[0]
                self.assertEqual(request.full_url, "https://example.test/mcp")
                self.assertEqual(request.get_method(), "POST")
                self.assertEqual(json.loads(request.data), {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "find_business_agent", "arguments": {"number": "+12345678901"}}})
                self.assertEqual(request.get_header("Content-type"), "application/json")
                self.assertEqual(request.get_header("Accept"), "application/json, text/event-stream")
                self.assertEqual(request.get_header("Authorization"), f"Bearer {key}" if key else None)

    def test_content(self):
        cases = [({"content": [{"type": "text", "text": '{"ok":true}'}]}, {"ok": True}),
                 ({"content": [{"type": "text", "text": "one"}, {"type": "image"}, {"type": "text", "text": "two"}]}, "one\ntwo"),
                 ({"content": [{"type": "text", "text": "ignored"}], "structuredContent": {"value": 3}}, {"value": 3}),
                 ({"content": [], "structuredContent": None}, None),
                 ({"content": []}, "")]
        for result, expected in cases:
            with self.subTest(result=result):
                client = OdileDirectClient(fetch=lambda request: (200, json.dumps({"jsonrpc": "2.0", "id": 1, "result": result}).encode()))
                self.assertEqual(client.call("any", {}), expected)

    def test_rpc_error(self):
        client = OdileDirectClient(fetch=lambda request: (200, b'{"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"bad arguments"}}'))
        with self.assertRaises(OdileError) as caught:
            client.call("x", {})
        self.assertEqual((caught.exception.code, caught.exception.message), (-32602, "bad arguments"))

    def test_http_errors(self):
        for status in (402, 429):
            for response in ({"error": {"message": "server says no"}}, {"message": "server says no"}):
                with self.subTest(status=status, response=response):
                    client = OdileDirectClient(fetch=lambda request: (status, json.dumps(response).encode()))
                    with self.assertRaises(OdileError) as caught:
                        client.call("x", {})
                    self.assertEqual((caught.exception.code, caught.exception.message), (status, "server says no"))

    def test_http_non_json_and_invalid_success(self):
        client = OdileDirectClient(fetch=lambda request: (503, b"not available"))
        with self.assertRaises(OdileError) as caught:
            client.call("x", {})
        self.assertEqual((caught.exception.code, caught.exception.message), (503, "not available"))
        client = OdileDirectClient(fetch=lambda request: (200, b"bad json"))
        with self.assertRaises(ValueError):
            client.call("x", {})

    def test_default_fetch_handles_http_error(self):
        from io import BytesIO
        error = HTTPError("https://example.test", 402, "Payment Required", {}, BytesIO(b'{"message":"pay"}'))
        with patch("llama_index.tools.odile.client.build_opener") as opener:
            opener.return_value.open.side_effect = error
            with self.assertRaises(OdileError) as caught:
                OdileDirectClient(base_url="https://example.test", timeout=7).call("x", {})
        self.assertEqual((caught.exception.code, caught.exception.message), (402, "pay"))
        self.assertEqual(opener.return_value.open.call_args.kwargs["timeout"], 7)
        self.assertTrue(error.closed)

    def test_default_fetch_success(self):
        from io import BytesIO
        response = BytesIO(b'{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"ok"}]}}')
        response.status = 200
        response.headers = {"Content-Type": "application/json"}
        with patch("llama_index.tools.odile.client.build_opener") as opener:
            opener.return_value.open.return_value = response
            self.assertEqual(OdileDirectClient().call("x", {}), "ok")


class ToolSpecTests(unittest.TestCase):
    def test_schemas_and_docstrings(self):
        # A catalog refresh must never widen what an existing agent can do.
        self.assertEqual(OdileDirectToolSpec.spec_functions, DEFAULT)
        self.assertEqual(set(SCHEMAS), set(DEFAULT + EXTRA))
        for name, tool in SCHEMAS.items():
            with self.subTest(name=name):
                method = getattr(OdileDirectToolSpec, name)
                parameters = dict(inspect.signature(method).parameters)
                parameters.pop("self")
                schema = tool["inputSchema"]
                self.assertEqual(set(parameters), set(schema["properties"]))
                self.assertEqual({k for k, p in parameters.items() if p.default is inspect.Parameter.empty}, set(schema.get("required", [])))
                self.assertTrue(all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in parameters.values()))
                for k, p in parameters.items():
                    if k not in schema.get("required", []):
                        self.assertIsNone(p.default)
                    self.assertIn(f'{k}: {schema["properties"][k]["description"]}', method.__doc__)
                self.assertTrue(inspect.getdoc(method).startswith(tool["description"]))
                self.assertEqual(method.__doc__, inspect.getdoc(method))

    def test_call_text_states_the_live_rules(self):
        text = OdileDirectToolSpec.call_business.__doc__
        self.assertIn("signed-in account’s first 3 answered calls are free, up to 180 seconds each", text)
        self.assertIn("after them, or for a longer call, it needs prepaid credits", text)
        self.assertIn("permission for this call", text)
        duration = SCHEMAS["call_business"]["inputSchema"]["properties"]["max_seconds"]
        self.assertIn("A free call ends within 180 seconds", duration["description"])
        for phrase in ("calls are on by default", "every day, 8:00 to 21:00", "purpose message"):
            self.assertIn(phrase, text)
        for retired in ("human opt-in", "Monday to Friday"):
            self.assertNotIn(retired, text)

    def test_profile_requires_explicit_selection_and_does_not_leak(self):
        self.assertEqual(OdileDirectToolSpec(client=Recorder()).spec_functions, DEFAULT)
        self.assertEqual(OdileDirectToolSpec(client=Recorder(), profile="default").spec_functions, DEFAULT)
        self.assertEqual(OdileDirectToolSpec(client=Recorder(), profile="direct").spec_functions, DEFAULT + EXTRA)
        self.assertEqual(OdileDirectToolSpec.spec_functions, DEFAULT)
        for profile in ("all", "Direct", "", 1, True, None, ["direct"]):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                OdileDirectToolSpec(client=Recorder(), profile=profile)

    def test_request_lifecycle_and_status_send_exact_inputs(self):
        client = Recorder()
        spec = OdileDirectToolSpec(client=client, profile="direct")
        req = {"request_id": "request-1"}
        opened = dict(biz="harbor", objective={"service": "Visit", "window": "Friday"},
                      customer_name="Test", callback_number="+15615550124")
        for name, args in [("open_request", opened), ("get_request", req),
                           ("claim_request", {**req, "code": "synthetic"}), ("cancel_request", req),
                           ("check_reply_status", {"thread_id": "thread-1"}),
                           ("check_reply_status", {"thread_id": "thread-1", "after_reply_count": 0}),
                           ("check_reply_status", {"thread_id": "thread-1", "after_reply_count": 2**53 - 1})]:
            getattr(spec, name)(**args)
            self.assertEqual(client.sent[-1], (name, args))
        self.assertEqual(len(client.sent), 7)

    def test_handoff_key_is_stable_across_profiles_but_distinct_per_request(self):
        client = Recorder()
        default, direct = OdileDirectToolSpec(client=client), OdileDirectToolSpec(client=client, profile="direct")
        reverse = {"meta": {"a": "café", "z": None}, "slot": "noon"}
        a = default.send_to_business(**{**BOOK, "request_id": "one"})
        b = direct.send_to_business(**{**BOOK, "data": reverse, "request_id": "one"})
        c = direct.send_to_business(**{**BOOK, "data": reverse, "request_id": "two"})
        self.assertEqual(a["request_id"], "one")
        self.assertEqual(a["data"], BOOK["data"])
        self.assertEqual(json.dumps(a["data"]), json.dumps(b["data"]))
        self.assertEqual(a["message_id"], b["message_id"])
        self.assertNotEqual(a["message_id"], c["message_id"])
        # The same key the LangChain toolkit and the hosted handoff use: JSON of [request_id, biz, skill, sorted data].
        wire = json.dumps(["one", "harbor", "book", json.loads(json.dumps(BOOK["data"], sort_keys=True))],
                          ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(a["message_id"], hashlib.sha256(wire.encode()).hexdigest()[:40])
        for spec in (default, direct):
            kept = spec.send_to_business(**{**BOOK, "request_id": "one", "message_id": "chosen"})
            self.assertEqual(kept["message_id"], "chosen")

    def test_legacy_send_keys_and_fresh_availability_reads(self):
        client = Recorder()
        for spec in (OdileDirectToolSpec(client=client), OdileDirectToolSpec(client=client, profile="direct")):
            for skill in ("book", "take_message", "book_first_available", "cancel_booking"):
                sent = spec.send_to_business(**{**BOOK, "skill": skill})
                expected = hashlib.sha256(("harbor" + skill + json.dumps(BOOK["data"], sort_keys=True)).encode()).hexdigest()[:40]
                self.assertEqual(sent, {**BOOK, "skill": skill, "message_id": expected})
            poll = dict(biz="harbor", skill="check_availability", data={})
            # No derived key: a repeated availability read must return current times, not a replay.
            self.assertEqual(spec.send_to_business(**poll), poll)
            self.assertEqual(spec.send_to_business(**poll, message_id="replay")["message_id"], "replay")

    def test_no_handoff_on_another_skill_or_with_a_bad_id(self):
        client = Recorder()
        spec = OdileDirectToolSpec(client=client)
        for change in ({"skill": "take_message"}, {"skill": "book_first_available"}, {"skill": "check_availability"},
                       {"request_id": ""}, {"request_id": "  "}, {"request_id": "x" * 161}, {"request_id": 7}):
            with self.subTest(change=change), self.assertRaises(OdileError) as caught:
                spec.send_to_business(**{**BOOK, "request_id": "one", **change})
            self.assertEqual(caught.exception.code, -32602)
        with self.assertRaises(OdileError) as caught:
            spec.send_to_business(**{**BOOK, "data": {"amount": float("nan")}, "request_id": "one"})
        self.assertEqual(caught.exception.code, -32602)
        self.assertEqual(client.sent, [])
        # None means the field was left out, as for every other optional input here.
        self.assertNotIn("request_id", spec.send_to_business(**{**BOOK, "request_id": None}))

    def test_call_purpose_keeps_consent_duration_and_question_limits(self):
        client = Recorder()
        spec = OdileDirectToolSpec(client=client)
        for extra in ({"purpose": "information", "questions": ["Open?"]}, {"purpose": "message", "max_seconds": 60}):
            self.assertEqual(spec.call_business(**{**self.call_args, **extra}), {**self.call_args, **extra})
        for change in ({"purpose": "sales"}, {"purpose": ""}, {"purpose": 1}, {"questions": []}, {"questions": ["Open?"]},
                       {"max_seconds": 601}, {"on_behalf_consent": 1}, {"on_behalf_consent": "true"},
                       {"on_behalf_consent": False}):
            with self.subTest(change=change), self.assertRaises(OdileError) as caught:
                spec.call_business(**{**self.call_args, "purpose": "message", **change})
            self.assertEqual(caught.exception.code, -32602)
        self.assertEqual(len(client.sent), 2)

    def test_client_rejects_contradictory_arguments_before_transport(self):
        client = OdileDirectClient(fetch=lambda _: self.fail("nothing may leave the client"))
        for name, args in [("call_business", {**self.call_args, "purpose": "message", "questions": []}),
                           ("call_business", {**self.call_args, "purpose": "sales"}),
                           ("send_to_business", {**BOOK, "skill": "take_message", "request_id": "one"}),
                           ("send_to_business", {**BOOK, "request_id": ""})]:
            with self.subTest(tool=name), self.assertRaises(OdileError) as caught:
                client.call(name, args)
            self.assertEqual(caught.exception.code, -32602)

    def test_reach_business_is_direct_only_requires_consent_and_sends_one_request(self):
        client = Recorder()
        spec = OdileDirectToolSpec(client=client, profile="direct")
        self.assertNotIn("reach_business", OdileDirectToolSpec(client=Recorder()).spec_functions)
        self.assertTrue(OdileDirectToolSpec.reach_business.__doc__.startswith(SCHEMAS["reach_business"]["description"]))
        spec.reach_business(**REACH, business_name="Harbor Plumbing")
        self.assertEqual(client.sent[-1], ("reach_business", {**REACH, "business_name": "Harbor Plumbing"}))
        sent = len(client.sent)
        for consent in (False, "true", 1, None):
            with self.subTest(consent=consent), self.assertRaises(ValueError):
                spec.reach_business(**{**REACH, "on_behalf_consent": consent})
        schema = spec.get_fn_schema_from_fn_name("reach_business")
        schema.model_validate(REACH)
        for bad in [{**REACH, "number": "5615550123"}, {**REACH, "need": ""}, {**REACH, "need": "x" * 501}, {**REACH, "on_behalf_consent": "true"},
                    {**REACH, "skill": "book"}, {k: v for k, v in REACH.items() if k != "message_id"}, {**REACH, "business_name": "x" * 121}]:
            with self.subTest(bad=sorted(bad)), self.assertRaises(Exception):
                schema.model_validate(bad)
        self.assertEqual(len(client.sent), sent)

    def test_all_methods_pass_arguments_and_drop_none(self):
        class Client:
            def call(self, name, arguments):
                return name, arguments
        spec = OdileDirectToolSpec(client=Client())
        values = {"string": "sample", "object": {"a": 1}, "array": ["a"], "boolean": True, "integer": 60}
        sample = lambda v: v["enum"][0] if "enum" in v else values[v["type"]]
        for name, tool in SCHEMAS.items():
            with self.subTest(name=name):
                schema = tool["inputSchema"]
                kwargs = {k: sample(v) for k, v in schema["properties"].items() if k in schema.get("required", [])}
                if name == "send_to_business":
                    # A handoff id is accepted with book only.
                    kwargs.update(skill="book", message_id="supplied")
                self.assertEqual(getattr(spec, name)(**kwargs), (name, kwargs))
                optional = {k: sample(v) for k, v in schema["properties"].items() if k not in schema.get("required", [])}
                self.assertEqual(getattr(spec, name)(**(kwargs | optional)), (name, kwargs | optional))

    def test_idempotency_key(self):
        class Client:
            def call(self, name, arguments):
                return arguments
        spec = OdileDirectToolSpec(client=Client())
        first = spec.send_to_business(biz="biz", skill="book", data={"b": 2, "a": 1})
        second = spec.send_to_business(biz="biz", skill="book", data={"a": 1, "b": 2})
        expected = hashlib.sha256(('bizbook' + json.dumps({"a": 1, "b": 2}, sort_keys=True)).encode()).hexdigest()[:40]
        self.assertEqual(first["message_id"], expected)
        self.assertEqual(first["message_id"], second["message_id"])
        self.assertEqual(spec.send_to_business(biz="biz", skill="book", data={}, message_id="mine")["message_id"], "mine")

    call_args = dict(number="+15615550123", business_name="Example", caller_name="Sam",
                     callback_number="+15615550124", need="Hours?", message_id="call-1",
                     on_behalf_consent=True)
    invalid_call_args = (
        *({"on_behalf_consent": v} for v in (False, None, 1, "false", "true")),
        *({"max_seconds": v} for v in (True, "60", 60.0, 59, 601)),
        *({"questions": v} for v in ("why", [None], [""], ["a" * 201], ["a"] * 6)),
        *({"message_id": v} for v in (None, "", "id" * 81)),
    )

    def test_call_guards_even_with_custom_client(self):
        client = Mock()
        spec = OdileDirectToolSpec(client=client)
        for override in self.invalid_call_args:
            with self.subTest(override=override), self.assertRaises(OdileError) as caught:
                spec.call_business(**(self.call_args | override))
            self.assertEqual(caught.exception.code, -32602)
        client.call.assert_not_called()
        for duration in (60, 600):
            args = dict(self.call_args, max_seconds=duration, questions=["a" * 200] * 5)
            spec.call_business(**args)
            client.call.assert_called_with("call_business", args)

    @unittest.skipUnless(HAS_CORE, "llama-index-core is not installed")
    def test_real_function_tool_schema_and_execution_require_explicit_consent(self):
        client = Mock()
        tool, = OdileDirectToolSpec(client=client).to_tool_list(["call_business"])
        schema = tool.metadata.fn_schema
        for override in self.invalid_call_args:
            args = self.call_args | override
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    schema.model_validate(args)
                with self.assertRaises(OdileError):
                    tool.call(**args)
        client.call.assert_not_called()
        self.assertIs(schema.model_json_schema()["properties"]["on_behalf_consent"]["const"], True)
        args = schema.model_validate(self.call_args).model_dump(exclude_none=True)
        tool.call(**args)
        client.call.assert_called_once_with("call_business", self.call_args)

    def test_constructor(self):
        spec = OdileDirectToolSpec(api_key="key", base_url="https://example.test")
        self.assertEqual((spec.client.api_key, spec.client.base_url), ("key", "https://example.test"))
        self.assertEqual(spec.client.timeout, 30)

    @unittest.skipUnless(HAS_CORE, "llama-index-core is not installed")
    def test_real_to_tool_list(self):
        from llama_index.core.tools import FunctionTool
        tools = OdileDirectToolSpec().to_tool_list()
        self.assertEqual([tool.metadata.name for tool in tools], DEFAULT)
        self.assertTrue(all(isinstance(tool, FunctionTool) for tool in tools))
        direct = OdileDirectToolSpec(profile="direct").to_tool_list()
        self.assertEqual([tool.metadata.name for tool in direct], DEFAULT + EXTRA)
        for tool in direct:
            with self.subTest(tool=tool.metadata.name):
                # What a model reads: the signature, then the hosted server's own description.
                self.assertIn(SCHEMAS[tool.metadata.name]["description"], tool.metadata.description)
                parameters = tool.metadata.get_parameters_dict()
                schema = SCHEMAS[tool.metadata.name]["inputSchema"]
                self.assertEqual(set(parameters["properties"]), set(schema["properties"]))
                self.assertEqual(set(parameters.get("required", [])), set(schema.get("required", [])))
        by_name = {tool.metadata.name: tool.metadata.get_parameters_dict() for tool in direct}
        objective = by_name["open_request"]["properties"]["objective"]
        target = by_name["open_request"].get("$defs", {}).get(objective.get("$ref", "").rpartition("/")[2], objective)
        self.assertEqual(set(target["required"]), {"service", "window"})
        purpose = json.dumps(by_name["call_business"]["properties"]["purpose"])
        self.assertIn("information", purpose)
        self.assertIn("message", purpose)

    @unittest.skipUnless(HAS_CORE, "llama-index-core is not installed")
    def test_real_tools_run_the_request_and_handoff_paths(self):
        client = Recorder()
        tools = {tool.metadata.name: tool for tool in OdileDirectToolSpec(client=client, profile="direct").to_tool_list()}
        tools["open_request"].call(biz="harbor", objective={"service": "Visit", "window": "Friday"},
                                   customer_name="Test", callback_number="+15615550124")
        self.assertEqual(client.sent[-1][0], "open_request")
        tools["send_to_business"].call(**BOOK, request_id="one")
        name, sent = client.sent[-1]
        self.assertEqual((name, sent["request_id"], len(sent["message_id"])), ("send_to_business", "one", 40))
        tools["check_reply_status"].call(thread_id="thread-1", after_reply_count=3)
        self.assertEqual(client.sent[-1], ("check_reply_status", {"thread_id": "thread-1", "after_reply_count": 3}))


if __name__ == "__main__":
    unittest.main()
