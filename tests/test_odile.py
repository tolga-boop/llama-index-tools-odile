import hashlib
import inspect
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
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

from llama_index.tools.odile import OdileDirectClient, OdileDirectToolSpec, OdileError

SCHEMAS = json.loads((Path(__file__).parent / "direct-tools.json").read_text())


class ClientTests(unittest.TestCase):
    def test_envelope_and_headers(self):
        for key in (None, "test-key"):
            with self.subTest(key=key):
                seen = []
                client = OdileDirectClient(base_url="https://example.test/mcp", api_key=key,
                                           fetch=lambda request: (seen.append(request) or (200, b'{"result":{"content":[]}}')))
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
                 ({}, "")]
        for result, expected in cases:
            with self.subTest(result=result):
                client = OdileDirectClient(fetch=lambda request: (200, json.dumps({"result": result}).encode()))
                self.assertEqual(client.call("any", {}), expected)

    def test_rpc_error(self):
        client = OdileDirectClient(fetch=lambda request: (200, b'{"error":{"code":-32602,"message":"bad arguments"}}'))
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
        with patch("llama_index.tools.odile.client.urlopen", side_effect=error) as urlopen:
            with self.assertRaises(OdileError) as caught:
                OdileDirectClient(base_url="https://example.test", timeout=7).call("x", {})
        self.assertEqual((caught.exception.code, caught.exception.message), (402, "pay"))
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 7)

    def test_default_fetch_success(self):
        from io import BytesIO
        response = BytesIO(b'{"result":{"content":[{"type":"text","text":"ok"}]}}')
        response.status = 200
        with patch("llama_index.tools.odile.client.urlopen", return_value=response):
            self.assertEqual(OdileDirectClient().call("x", {}), "ok")


class ToolSpecTests(unittest.TestCase):
    def test_schemas_and_docstrings(self):
        self.assertEqual(set(OdileDirectToolSpec.spec_functions), set(SCHEMAS))
        self.assertEqual(len(OdileDirectToolSpec.spec_functions), 10)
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

    def test_all_methods_pass_arguments_and_drop_none(self):
        class Client:
            def call(self, name, arguments):
                return name, arguments
        spec = OdileDirectToolSpec(client=Client())
        values = {"string": "sample", "object": {"a": 1}, "array": ["a"], "boolean": True, "integer": 60}
        for name, tool in SCHEMAS.items():
            with self.subTest(name=name):
                schema = tool["inputSchema"]
                kwargs = {k: values[v["type"]] for k, v in schema["properties"].items() if k in schema.get("required", [])}
                if name == "send_to_business":
                    kwargs["message_id"] = "supplied"
                self.assertEqual(getattr(spec, name)(**kwargs), (name, kwargs))
                optional = {k: values[v["type"]] for k, v in schema["properties"].items() if k not in schema.get("required", [])}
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

    def test_constructor(self):
        spec = OdileDirectToolSpec(api_key="key", base_url="https://example.test")
        self.assertEqual((spec.client.api_key, spec.client.base_url), ("key", "https://example.test"))
        self.assertEqual(spec.client.timeout, 30)

    @unittest.skipUnless(HAS_CORE, "llama-index-core is not installed")
    def test_real_to_tool_list(self):
        from llama_index.core.tools import FunctionTool
        tools = OdileDirectToolSpec().to_tool_list()
        self.assertEqual(len(tools), 10)
        self.assertTrue(all(isinstance(tool, FunctionTool) for tool in tools))


if __name__ == "__main__":
    unittest.main()
