"""Offline receipts and real loopback transport. No business traffic."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from urllib.error import HTTPError
from unittest.mock import MagicMock, patch

from llama_index.tools.odile import OdileDirectClient, OdileError


def reply(rpc_id=1, value="café"):
    return {"jsonrpc": "2.0", "id": rpc_id, "result": {"structuredContent": value}}


def encode(obj):
    return json.dumps(obj, ensure_ascii=False).encode()


def event(obj):
    return b"data: " + encode(obj) + b"\n\n"


def text_reply(*parts, rpc_id=1):
    content = [{"type": "text", "text": part} for part in parts]
    return {"jsonrpc": "2.0", "id": rpc_id, "result": {"content": content}}


def invoke(data, status=200):
    return OdileDirectClient(fetch=lambda _: (status, data)).call("test", {})


class ReceiptTests(unittest.TestCase):
    def test_contact_requires_literal_consent_and_a_nonblank_retry_key_before_fetch(self):
        fetch = MagicMock(return_value=(200, encode(reply())))
        client = OdileDirectClient(fetch=fetch)

        class MisleadingInputs(dict):
            def get(self, key, default=None):
                return True if key == "on_behalf_consent" else super().get(key, default)

        invalid = [None, [], {}, {"message_id": "r"}, {"on_behalf_consent": True},
                   MisleadingInputs(message_id="r", on_behalf_consent=False)]
        invalid += [{"message_id": "r", "on_behalf_consent": value}
                    for value in (None, False, "true", 1, [True])]
        invalid += [{"on_behalf_consent": True, "message_id": key}
                    for key in (None, 1, False, "", " \t\n", " \ufeff", "x" * 161, "🌐" * 81)]
        for name in ("call_business", "reach_business"):
            for arguments in invalid:
                with self.subTest(name=name, arguments=arguments):
                    with self.assertRaises(OdileError) as caught:
                        client.call(name, arguments)
                    self.assertEqual(caught.exception.code, -32602)
        fetch.assert_not_called()

    def test_contact_preserves_the_supplied_key_and_sends_once_per_invocation(self):
        sent = []

        def fetch(request):
            sent.append(json.loads(request.data))
            return 200, encode(reply(len(sent)))

        client = OdileDirectClient(fetch=fetch)
        expected = []
        for name in ("call_business", "reach_business"):
            for key in ("r", "a" * 160, "🌐" * 80):
                arguments = {"number": "+15615550100", "business_name": "Fixture", "need": "Test",
                             "caller_name": "Pat", "callback_number": "+15615550199",
                             "on_behalf_consent": True, "message_id": key}
                expected.append({"name": name, "arguments": dict(arguments)})
                self.assertEqual(client.call(name, arguments), "café")
        self.assertEqual([r["params"] for r in sent], expected)

    def test_matching_malformed_response_stops_before_later_success(self):
        for bad in ({"error": {}, "result": {}}, {"result": None}, {"error": None},
                    {"result": {"content": "bad"}}, {"result": {}},
                    {"jsonrpc": "1.0", "result": {}}, {"error": {"code": False, "message": "no"}}):
            frame = {"jsonrpc": "2.0", "id": 1, **bad}
            with self.subTest(bad=bad), self.assertRaisesRegex(OdileError, "before retrying"):
                invoke(event(frame) + event(reply(1, {"booked": True})))

    def test_nonempty_unparseable_event_cannot_be_overridden(self):
        for raw in (b'{"jsonrpc":"2.0","id":1,"result":null,"result":{}}', b'{"id":1,', b'\xff'):
            with self.subTest(raw=raw), self.assertRaisesRegex(OdileError, "before retrying"):
                invoke(b"data: " + raw + b"\n\n" + event(reply(1, {"booked": True})))
        self.assertEqual(invoke(b"data:  \t\r\n\r\n" + event(reply())), "café")

    def test_tool_error_never_returns_a_success_or_non_boolean_flag(self):
        for render in (encode, event):
            for flag in (True, "false", 0, None):
                for frame in (reply(1, {"booked": True}), text_reply('{"booked":true}')):
                    frame["result"]["isError"] = flag
                    with self.subTest(flag=flag, frame=frame, render=render):
                        with self.assertRaisesRegex(OdileError, "before retrying") as caught:
                            invoke(render(frame))
                        self.assertEqual(caught.exception.code, -32603)
            valid = reply(1, {"booked": True})
            valid["result"]["isError"] = False
            self.assertEqual(invoke(render(valid)), {"booked": True})

    def test_refusal_cannot_also_confirm_a_booking(self):
        for detail in ({"error": " "}, {"error": "refused", "booked": True},
                       {"error": "refused", "ok": True}, {"error": "refused", "success": True},
                       {"error": "refused", "task": {"status": {"state": "completed"}}}):
            for frame in (text_reply(json.dumps(detail)), reply(1, detail)):
                frame["result"]["isError"] = True
                with self.subTest(detail=detail, frame=frame), self.assertRaises(OdileError):
                    invoke(encode(frame))

    def test_success_cannot_include_a_refusal_without_is_error(self):
        for key in ("booked", "ok", "success"):
            detail = {key: True, "error": "slot_taken"}
            for frame in (reply(1, detail), text_reply(json.dumps(detail))):
                for render in (encode, event):
                    with self.subTest(key=key, frame=frame, render=render):
                        with self.assertRaisesRegex(OdileError, "before retrying") as caught:
                            invoke(render(frame))
                        self.assertEqual(caught.exception.code, -32603)

    def test_error_object_cannot_confirm_a_booking(self):
        refusal = {"error": {"code": -32000, "message": "slot_taken"}}
        separate = text_reply(json.dumps(refusal))
        separate["result"]["structuredContent"] = {"booked": True}
        for frame in (reply(1, {"booked": True, **refusal}), separate):
            for render in (encode, event):
                with self.subTest(frame=frame, render=render), self.assertRaises(OdileError):
                    invoke(render(frame))

    def test_structured_success_cannot_hide_conflicting_text(self):
        for parts in (('{"error":"slot_taken","booked":false}',),
                      ('{"booked":false}',), ('{"error":"slot_taken"}',),
                      ("Receipt", '\ufeff{"error":', '"slot_taken"}', "End"),
                      ('{"booked":true}', '{"booked":false}'),
                      ('{"booked":false,"booked":true}',)):
            frame = text_reply(*parts)
            frame["result"].update(isError=False, structuredContent={"booked": True})
            for render in (encode, event):
                with self.subTest(parts=parts, render=render):
                    with self.assertRaisesRegex(OdileError, "before retrying") as caught:
                        invoke(render(frame))
                    self.assertEqual(caught.exception.code, -32603)
                    self.assertNotIn("slot_taken", caught.exception.message)

    def test_success_preserves_notes_and_matching_receipts(self):
        value = {"booked": True, "reference": "abc"}
        for parts in (("Your booking is confirmed.",), ('{"booked":true}',),
                      ("Receipt", '{"booked":', 'true}', "Thank you"),
                      ('{"error":"  "}',), ('{"error":null}',), ('{"error":false}',), ('{"previous":{"booked":false}}',),
                      ("History", '{"previous":', '{"booked":false}', '}', "Done"),
                      ('The example {"booked":false} is not your receipt.',)):
            frame = text_reply(*parts)
            frame["result"]["structuredContent"] = value
            for render in (encode, event):
                with self.subTest(parts=parts, render=render):
                    self.assertEqual(invoke(render(frame)), value)

    def test_direct_refusals_keep_claim_payment_and_fallback_details(self):
        for detail in ({"error": "not_found", "claim_url": "https://example.test/claim",
                        "voice_fallback": {"available": True}},
                       {"error": "payment_required", "payment_required": {"booked": False}},
                       {"error": "payment_required", "payment": {"status": "pending"}}):
            text = text_reply(json.dumps(detail))
            text["result"].update(isError=True, structuredContent={"booked": True})
            structured = reply(1, detail)
            structured["result"]["isError"] = True
            for frame in (text, structured):
                for render in (encode, event):
                    with self.subTest(frame=frame, render=render):
                        self.assertEqual(invoke(render(frame)), detail)

    def test_stale_reply_cannot_complete_a_retry(self):
        requests = []

        def fetch(request):
            requests.append(json.loads(request.data))
            return 200, encode(reply())

        client = OdileDirectClient(fetch=fetch)
        args = {"message_id": "stable-booking-id", "skill": "book"}
        self.assertEqual(client.call("send_to_business", args), "café")
        with self.assertRaisesRegex(OdileError, "before retrying"):
            client.call("send_to_business", args)
        self.assertEqual([r["id"] for r in requests], [1, 2])
        self.assertEqual([r["params"]["arguments"] for r in requests], [args, args])

    def test_wrong_envelopes_are_never_receipts(self):
        for bad in (reply(2), reply(True), reply("1"), reply(None), {"result": reply()["result"]},
                    {**reply(), "jsonrpc": "1.0"}, {**reply(), "method": "ping"},
                    {**reply(), "error": {}}, {**reply(), "result": {}},
                    {**reply(), "result": {"content": [{"type": "text", "text": 1}]}},
                    1, None, []):
            with self.subTest(bad=bad), self.assertRaises(OdileError) as caught:
                invoke(encode(bad))
            self.assertEqual(caught.exception.code, -32603)

    def test_two_replies_for_one_request_in_a_batch_are_ambiguous(self):
        batch = [reply(1, "booked"), reply(1, "refused")]
        for render in (encode, event):
            with self.subTest(render=render), self.assertRaises(OdileError):
                invoke(render(batch))

    def test_json_batch_and_sse_skip_unrelated_frames(self):
        frames = [reply(8, "other"), {**reply(), "method": "ping"},
                  {"jsonrpc": "2.0", "method": "notifications/progress"}, reply()]
        self.assertEqual(invoke(encode(frames)), "café")
        self.assertEqual(invoke(b"".join(map(event, frames))), "café")
        self.assertEqual(invoke(event(reply(1, False))), False)

    def test_sse_bom_comments_multiline_utf8_and_line_endings(self):
        for eol in (b"\n", b"\r", b"\r\n"):
            rows = [b"\xef\xbb\xbf: ping", b"", b"event: message", b'data: {"id":1,',
                    b'data:"jsonrpc":"2.0","result":{"content":[{"type":"text","text":"caf\xc3\xa9"}]}}',
                    b"", b""]
            with self.subTest(eol=eol):
                self.assertEqual(invoke(eol.join(rows)), "café")
        self.assertEqual(invoke(event(reply()).rstrip()), "café")

    def test_error_ids_and_http_status(self):
        fault = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "slow down"}}
        for status, rpc_id, code in ((200, 1, -32000), (429, 1, 429), (429, None, 429)):
            for render in (encode, event):
                with self.subTest(status=status, rpc_id=rpc_id), self.assertRaises(OdileError) as caught:
                    invoke(render({**fault, "id": rpc_id}), status)
                self.assertEqual((caught.exception.code, caught.exception.message), (code, "slow down"))
        for body, status in ((encode({**fault, "id": 2}), 429), (event({**fault, "id": None}), 200),
                             (encode(reply()), 403), (b"", 401), (b"bad json", 200)):
            with self.subTest(status=status), self.assertRaises(OdileError) as caught:
                invoke(body, status)
            self.assertEqual(caught.exception.code, status if status != 200 else -32603)
            self.assertNotIn("slow down", caught.exception.message)

    def test_fetch_can_supply_json_text_as_well_as_bytes(self):
        self.assertEqual(invoke(encode(reply()).decode()), "café")

    def test_byte_limit_applies_up_to_the_receipt(self):
        with patch("llama_index.tools.odile.client.MAX_BYTES", 128, create=True):
            self.assertEqual(invoke(event(reply()) + b"x" * 256), "café")
            for data in (encode(reply(1, "x" * 129)), b":" + b"x" * 129 + b"\n\n" + event(reply())):
                with self.assertRaisesRegex(OdileError, "limit"):
                    invoke(data)

    def test_direct_client_rejects_unconfirmed_or_overlimit_call_before_fetch(self):
        client = OdileDirectClient(fetch=lambda _: self.fail("call must not leave client"))
        for args in ({}, {"on_behalf_consent": False}, {"on_behalf_consent": "true"},
                     {"on_behalf_consent": 1}, {"on_behalf_consent": True, "max_seconds": 601},
                     {"on_behalf_consent": True, "max_seconds": "60"}):
            with self.subTest(args=args), self.assertRaises(OdileError) as caught:
                client.call("call_business", {"message_id": "call-1", **args})
            self.assertEqual(caught.exception.code, -32602)

    def test_ambiguous_and_non_json_receipts_do_not_count(self):
        for raw in (b'{"jsonrpc":"2.0","id":9,"id":1,"result":{"structuredContent":true}}',
                    b'{"jsonrpc":"2.0","id":1,"result":{"structuredContent":NaN}}',
                    b'{"jsonrpc":"2.0","id":1,"result":{"structuredContent":Infinity}}',
                    b'{"jsonrpc":"2.0","id":1,"result":{"structuredContent":1e400}}'):
            for body in (raw, b"data: " + raw + b"\n\n"):
                with self.subTest(body=body), self.assertRaises(OdileError):
                    invoke(body)

    def test_unsafe_json_in_text_content_cannot_fall_back_to_a_confirmation(self):
        for render in (encode, event):
            for text in ('{"booked":true,"amount":1e400}', '{"booked":false,"booked":true}'):
                with self.subTest(text=text, render=render):
                    with self.assertRaisesRegex(OdileError, "before retrying") as caught:
                        invoke(render(text_reply(text)))
                    self.assertEqual(caught.exception.code, -32603)
                    self.assertNotIn(text, caught.exception.message)

    def test_unsafe_nested_and_split_text_receipts(self):
        for render in (encode, event):
            for parts in (('{"slot":{"id":1,', '"id":2}}'), ('[{"total":-1e400}]',),
                          ('{"total":NaN}',), ("Infinity",), ('\ufeff{"total":1e400}',)):
                with self.subTest(parts=parts, render=render), self.assertRaises(OdileError):
                    invoke(render(text_reply(*parts)))

    def test_prose_cannot_hide_an_unsafe_receipt_in_a_separate_block(self):
        for render in (encode, event):
            for parts in (('{"booked":false,"booked":true}', "Thank you"),
                          ("Booking", '{"amount":1e400}')):
                with self.subTest(parts=parts, render=render), self.assertRaises(OdileError):
                    invoke(render(text_reply(*parts)))
            self.assertEqual(invoke(render(text_reply("Booking", '{"booked":false}'))),
                             'Booking\n{"booked":false}')

    def test_split_receipts_between_prose_blocks_are_checked(self):
        for render in (encode, event):
            for parts in (('{"booked":false,', '"booked":true}', "Thank you"),
                          ("Booking", '{"amount":', '1e400}'),
                          ("Receipt", '\ufeff [', '{"id":1,', '"id":2}', ']  ', "Done")):
                with self.subTest(parts=parts, render=render):
                    with self.assertRaisesRegex(OdileError, "Invalid JSON in MCP text") as caught:
                        invoke(render(text_reply(*parts)))
                    self.assertEqual(caught.exception.code, -32603)
                    # Malformed successful replies have always been a ValueError here too.
                    self.assertIsInstance(caught.exception, ValueError)
            for parts in (("Booking", '{"amount":', '12.50}', "Done"),
                          ('{"amount":', '1e400} is an example', "Done"),
                          ("Notes", "[priority]", "café")):
                with self.subTest(parts=parts, render=render):
                    self.assertEqual(invoke(render(text_reply(*parts))), "\n".join(parts))

    def test_text_receipts_preserve_json_values_and_ordinary_text(self):
        for render in (encode, event):
            for text in ("1e400 is a reference", "NaN is unavailable", "café", "\ufeffmessage", ""):
                with self.subTest(text=text, render=render):
                    self.assertEqual(invoke(render(text_reply(text))), text)
            self.assertEqual(invoke(render(text_reply('{"booked":false,', '"total":1.25e2}'))),
                             {"booked": False, "total": 125.0})
            self.assertIsNone(invoke(render(text_reply("null"))))
            self.assertEqual(invoke(render(text_reply('"1e400"'))), "1e400")

    def test_gateway_message_survives_an_empty_nested_error(self):
        with self.assertRaises(OdileError) as caught:
            invoke(encode({"error": {"code": -32000}, "message": "wait 60s"}), 429)
        self.assertEqual((caught.exception.code, caught.exception.message), (429, "wait 60s"))

    def test_buffered_event_ignores_unknown_fields_and_empty_data(self):
        for prefix in (b"data\n\n", b"unknown: value\r", b":\n", b"\n" * 100):
            with self.subTest(prefix=prefix):
                self.assertEqual(invoke(prefix + event(reply())), "café")

    def test_direct_client_question_caps(self):
        client = OdileDirectClient(fetch=lambda _: self.fail("call must not leave client"))
        for questions in (["q"] * 6, ["q" * 201], "x", [None], [""]):
            with self.subTest(questions=questions), self.assertRaises(OdileError):
                client.call("call_business", {"on_behalf_consent": True, "message_id": "call-1", "questions": questions})

    def test_receipt_arriving_after_deadline_never_completes_a_request(self):
        for status in (200, 429):
            stream = MagicMock()
            stream.status = status
            stream.headers = {"Content-Type": "text/event-stream"}
            stream.read1.return_value = event(reply())
            with self.subTest(status=status), patch("llama_index.tools.odile.client.build_opener") as opener:
                opener.return_value.open.return_value = stream
                with patch("llama_index.tools.odile.client.monotonic", side_effect=[0, 0, 2]):
                    with self.assertRaisesRegex(OdileError, "interrupted") as caught:
                        OdileDirectClient(timeout=1).call("test", {})
                self.assertEqual(caught.exception.code, -32603 if status == 200 else status)
                stream.__exit__.assert_called_once()

    def test_http_error_without_headers_preserves_status(self):
        error = HTTPError("https://example.test", 429, "Busy", None, BytesIO(b"wait"))
        with patch("llama_index.tools.odile.client.build_opener") as opener:
            opener.return_value.open.side_effect = error
            with self.assertRaises(OdileError) as caught:
                OdileDirectClient().call("test", {})
        self.assertEqual((caught.exception.code, caught.exception.message), (429, "wait"))
        self.assertTrue(error.closed)

    def test_one_byte_read_boundaries_and_no_read_after_receipt(self):
        data = b"\xef\xbb\xbf: ping\r\ndata: " + encode(reply()) + b"\r\n\r\n"
        stream = MagicMock()
        stream.status = 200
        stream.headers = {"Content-Type": "Text/Event-Stream; charset=utf-8"}
        stream.read1.side_effect = [bytes([byte]) for byte in data] + [AssertionError("extra read")]
        with patch("llama_index.tools.odile.client.build_opener") as opener:
            opener.return_value.open.return_value = stream
            self.assertEqual(OdileDirectClient().call("test", {}), "café")
        stream.__exit__.assert_called_once()


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.paths = []
        self.requests = []
        self.release = threading.Event()
        test = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                test.paths.append(("GET", self.path))
                self.send_error(404)

            def do_POST(self):
                test.paths.append(("POST", self.path))
                rpc = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                test.requests.append(rpc)
                status, headers, body = test.respond(rpc["id"])
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                if "Content-Length" not in headers:
                    test.release.wait(5)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.release.set)
        self.client = OdileDirectClient(f"http://127.0.0.1:{server.server_port}/direct", timeout=0.6)

    def test_conflict_ends_stream_before_later_success_without_replay(self):
        def respond(i):
            frame = text_reply('{"error":"slot_taken","booked":false}', rpc_id=i)
            frame["result"]["structuredContent"] = {"booked": True}
            return (200, {"Content-Type": "text/event-stream"},
                    event(frame) + event(reply(i, {"booked": True})))

        self.respond = respond
        args = {"biz": "demo", "skill": "book", "data": {"slot": "noon"}, "message_id": "stable"}
        with self.assertRaisesRegex(OdileError, "before retrying") as caught:
            self.client.call("send_to_business", args)
        self.assertEqual(caught.exception.code, -32603)
        self.assertEqual(self.paths, [("POST", "/direct")])
        self.assertEqual(self.requests[0]["params"]["arguments"], args)
        self.assertFalse(self.release.is_set())

    def test_booking_refusal_and_explicit_retry_use_one_key_without_replay(self):
        detail = {"error": "payment_required", "buy_url": "https://example.test/top-up",
                  "message": "Top up and retry with the same message_id."}

        def respond(i):
            frame = text_reply(json.dumps(detail), rpc_id=i)
            frame["result"]["isError"] = True
            if i == 1:
                frame["result"]["structuredContent"] = {"booked": True}
            else:
                frame["result"] = None
            return (200, {"Content-Type": "text/event-stream"},
                    event(frame) + event(reply(i, {"booked": True})))

        self.respond = respond
        args = {"biz": "demo", "skill": "book", "data": {"slot": "noon"}, "message_id": "stable"}
        self.assertEqual(self.client.call("send_to_business", args), detail)
        self.assertEqual(self.paths, [("POST", "/direct")])
        with self.assertRaisesRegex(OdileError, "before retrying"):
            self.client.call("send_to_business", args)
        self.assertEqual(self.paths, [("POST", "/direct")] * 2)
        self.assertEqual([r["id"] for r in self.requests], [1, 2])
        self.assertEqual([r["params"]["arguments"] for r in self.requests], [args, args])
        self.assertFalse(self.release.is_set())

    def test_held_open_booking_retries_keep_one_key_and_distinct_rpc_ids(self):
        from llama_index.tools.odile import OdileDirectToolSpec
        spec = OdileDirectToolSpec(client=self.client)
        self.respond = lambda i: (200, {"Content-Type": "text/event-stream"},
                                  event(reply(i - 1, "stale")) + event(reply(i, {"receipt": i})))
        for i, data in enumerate(({"a": 1, "b": 2}, {"b": 2, "a": 1}) * 3, 1):
            value = spec.send_to_business(biz="demo", skill="book", data=data)
            self.assertEqual(value, {"receipt": i})
        self.assertEqual(self.paths, [("POST", "/direct")] * 6)
        self.assertEqual([r["id"] for r in self.requests], list(range(1, 7)))
        keys = {r["params"]["arguments"]["message_id"] for r in self.requests}
        self.assertEqual(len(keys), 1)
        self.assertTrue(next(iter(keys)))
        self.assertFalse(self.release.is_set())

    def test_held_open_receipt_does_not_wait_for_disconnect(self):
        self.respond = lambda i: (200, {"Content-Type": "text/event-stream; charset=utf-8"},
                                  event(reply(i + 1, "wrong")) + event(reply(i)))
        self.assertEqual(self.client.call("test", {}), "café")
        self.assertEqual(self.paths, [("POST", "/direct")])

    def test_ambiguous_booking_text_stops_before_later_success_without_replay(self):
        from llama_index.tools.odile import OdileDirectToolSpec
        spec = OdileDirectToolSpec(client=self.client)
        self.respond = lambda i: (200, {"Content-Type": "text/event-stream"},
                                  event(text_reply('{"booked":false,"booked":true}', rpc_id=i))
                                  + event(reply(i, {"booked": True})))
        with self.assertRaisesRegex(OdileError, "before retrying"):
            spec.send_to_business(biz="demo", skill="book", data={"slot": "noon"})
        self.assertEqual(self.paths, [("POST", "/direct")])
        self.assertFalse(self.release.is_set())

    def test_chunked_stream_returns_before_last_http_chunk(self):
        def respond(i):
            wire = event(reply(i)).replace(b"\n", b"\r\n")
            body = b"".join(b"1\r\n" + bytes([byte]) + b"\r\n" for byte in wire)
            return 200, {"Content-Type": "text/event-stream", "Transfer-Encoding": "chunked"}, body

        self.respond = respond
        self.assertEqual(self.client.call("test", {}), "café")
        self.assertEqual(self.paths, [("POST", "/direct")])

    def test_held_open_rate_limit(self):
        def respond(i):
            return 429, {"Content-Type": "text/event-stream"}, event({
                "jsonrpc": "2.0", "id": None, "error": {"code": -32000, "message": "wait 10s"}})
        self.respond = respond
        with self.assertRaises(OdileError) as caught:
            self.client.call("test", {})
        self.assertEqual((caught.exception.code, caught.exception.message), (429, "wait 10s"))

    def test_interruption_cannot_complete_partial_receipt(self):
        for status in (200, 429):
            self.respond = lambda i: (status, {"Content-Type": "text/event-stream"}, event(reply(i)).rstrip())
            with self.subTest(status=status), self.assertRaises(OdileError) as caught:
                self.client.call("test", {})
            self.assertEqual(caught.exception.code, -32603 if status == 200 else status)

    def test_truncated_content_length_is_not_clean_eof(self):
        self.respond = lambda i: (200, {"Content-Type": "text/event-stream", "Content-Length": "600"},
                                  event(reply(i)).rstrip())
        with self.assertRaises(OdileError):
            self.client.call("test", {})

    def test_redirects_never_send_a_second_request(self):
        for status in (301, 302, 303, 307, 308):
            self.respond = lambda i: (status, {"Location": "/other", "Content-Length": "0"}, b"")
            with self.subTest(status=status), self.assertRaises(OdileError) as caught:
                self.client.call("test", {})
            self.assertEqual(caught.exception.code, status)
        self.assertEqual(self.paths, [("POST", "/direct")] * 5)


class ServerErrorTextTests(unittest.TestCase):
    """0.2.3: a failed tool call keeps the server's own words in the exception (13 Dec 2026)."""

    def failed(self, *parts, structured=None):
        result = {"isError": True, "content": [{"type": "text", "text": part} for part in parts]}
        if structured is not None:
            result["structuredContent"] = structured
        return {"jsonrpc": "2.0", "id": 1, "result": result}

    def test_plain_text_error_is_kept(self):
        text = ("MCP error -32602: Input validation error: Invalid arguments for tool find_business_agent: "
                "Invalid input: expected string, received undefined at number")
        with self.assertRaises(OdileError) as caught:
            invoke(encode(self.failed(text)))
        self.assertEqual(caught.exception.code, -32603)
        self.assertIn("expected string, received undefined at number", str(caught.exception))
        self.assertIn("Check the action status before retrying.", str(caught.exception))

    def test_refusal_that_also_claims_success_keeps_its_text_but_is_still_refused(self):
        with self.assertRaises(OdileError) as caught:
            invoke(encode(self.failed('{"error": "slot_taken", "booked": true}')))
        self.assertIn("slot_taken", str(caught.exception))

    def test_long_or_empty_text(self):
        with self.assertRaises(OdileError) as caught:
            invoke(encode(self.failed("x" * 2000)))
        self.assertLess(len(str(caught.exception)), 600)
        with self.assertRaises(OdileError) as caught:
            invoke(encode(self.failed()))
        self.assertIn("MCP tool failed.", str(caught.exception))

    def test_direct_refusal_is_still_returned_as_a_value(self):
        detail = invoke(encode(self.failed('{"error": "payment_required", "buy_url": "https://odilelabs.com/developers"}')))
        self.assertEqual(detail["error"], "payment_required")
