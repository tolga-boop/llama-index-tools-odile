"""LlamaIndex tools for Odile Direct."""

import hashlib
import json
from functools import lru_cache
from inspect import signature
from pathlib import Path
from typing import Annotated, Literal

from llama_index.core.tools.tool_spec.base import BaseToolSpec
from typing_extensions import TypedDict  # Pydantic needs this TypedDict before Python 3.12.

from .client import OdileDirectClient, OdileError, _validate_call, _validate_send

# The hosted server's own text and inputs for each tool, as /mcp/direct lists them.
SCHEMAS = json.loads(Path(__file__).with_name("direct-tools.json").read_text(encoding="utf-8"))

# A catalog refresh must never expand an existing agent's capabilities.
DEFAULT_TOOLS = ('find_business_agent', 'send_to_business', 'get_replies', 'reply_to_business', 'call_business',
                 'get_call_result', 'answer_call_question', 'get_direct_usage', 'get_direct_payment', 'get_m2m_network')
DIRECT_TOOLS = ('open_request', 'get_request', 'claim_request', 'cancel_request', 'check_reply_status', 'reach_business')

_NOTES = {
    "send_to_business": "When message_id is omitted, a deterministic SHA-256 retry key is made from biz, skill, sorted"
                        " data and any request_id. An availability check gets no such key, so it reads fresh times.",
}


class Objective(TypedDict):
    """What the customer wants done (service) and when (window)."""

    service: str
    window: str


def _described(method):
    """Give a tool the catalog's words, so its text cannot drift from its inputs."""
    tool = SCHEMAS[method.__name__]
    lines = [tool["description"]]
    if method.__name__ in _NOTES:
        lines += ["", _NOTES[method.__name__]]
    properties = tool["inputSchema"].get("properties", {})
    if properties:
        lines += ["", "Args:", *(f"    {name}: {spec['description']}" for name, spec in properties.items())]
    method.__doc__ = "\n".join(lines)
    return method


def _explicit_consent(value):
    if value is not True:
        raise ValueError("Explicit consent is required to call a business.")
    return value


def _prepare_send(arguments):
    _validate_send(arguments)
    if "request_id" in arguments:
        # The service fingerprints the serialized data as well as the handoff id.
        # Normalize nested key order on the wire, including for a supplied key.
        try:
            arguments["data"] = json.loads(json.dumps(arguments["data"], sort_keys=True, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise OdileError(-32602, "Booking data must be plain JSON.") from error
        value = json.dumps([arguments["request_id"], arguments["biz"], arguments["skill"], arguments["data"]],
                           ensure_ascii=False, separators=(",", ":"))
    elif "message_id" in arguments or arguments["skill"] == "check_availability":
        # A supplied key is kept. An availability read gets none, so the answer is current.
        return
    else:
        # Keep ordinary retries byte-compatible with 0.1.x.
        value = arguments["biz"] + arguments["skill"] + json.dumps(arguments["data"], sort_keys=True)
    if "message_id" not in arguments:
        arguments["message_id"] = hashlib.sha256(value.encode()).hexdigest()[:40]


@lru_cache(maxsize=1)
def _call_schema():
    # FunctionTool may call the method directly or consumers may validate
    # first. Reject coercions before they can turn a string into consent.
    from pydantic import BeforeValidator, Field, StrictInt, create_model

    fields = {name: (param.annotation, ... if param.default is param.empty else param.default)
              for name, param in signature(OdileDirectToolSpec.call_business).parameters.items()
              if name != "self"}
    question = Annotated[str, Field(min_length=1, max_length=200)]
    fields.update(
        on_behalf_consent=(Annotated[Literal[True], BeforeValidator(_explicit_consent)], ...),
        max_seconds=(Annotated[StrictInt, Field(ge=60, le=600)] | None, None),
        questions=(Annotated[list[question], Field(max_length=5)] | None, None),
        message_id=(Annotated[str, Field(min_length=1, max_length=160, pattern=r"\S")], ...),
    )
    return create_model("call_business", **fields)


@lru_cache(maxsize=1)
def _reach_schema():
    # The same care as _call_schema: a string must never become consent, and the hosted limits apply before sending.
    from pydantic import BeforeValidator, ConfigDict, Field, create_model

    number = Annotated[str, Field(pattern=r"^\+[1-9]\d{6,14}$")]
    return create_model(
        "reach_business", __config__=ConfigDict(extra="forbid"),
        number=(number, ...), need=(Annotated[str, Field(min_length=1, max_length=500)], ...),
        caller_name=(Annotated[str, Field(min_length=1, max_length=100)], ...), callback_number=(number, ...),
        on_behalf_consent=(Annotated[Literal[True], BeforeValidator(_explicit_consent)], ...),
        message_id=(Annotated[str, Field(min_length=1, max_length=160)], ...),
        business_name=(Annotated[str, Field(min_length=1, max_length=120)] | None, None),
    )


class OdileDirectToolSpec(BaseToolSpec):
    spec_functions = list(DEFAULT_TOOLS)

    def __init__(self, api_key=None, base_url="https://odilelabs.com/mcp/direct", client=None, profile="default"):
        if not isinstance(profile, str) or profile not in ("default", "direct"):
            raise ValueError('profile must be "default" or "direct".')
        self.client = client if client is not None else OdileDirectClient(base_url=base_url, api_key=api_key)
        self.profile = profile
        # The profile decides what an agent is shown. The service enforces identity, grants and limits.
        self.spec_functions = [*DEFAULT_TOOLS, *(DIRECT_TOOLS if profile == "direct" else ())]

    def get_fn_schema_from_fn_name(self, fn_name, spec_functions=None):
        if fn_name == "call_business":
            return _call_schema()
        if fn_name == "reach_business":
            return _reach_schema()
        return super().get_fn_schema_from_fn_name(fn_name, spec_functions)

    @_described
    def find_business_agent(self, *, number: str) -> dict | str:
        arguments = {"number": number}
        return self.client.call("find_business_agent", {k: v for k, v in arguments.items() if v is not None})

    @_described
    def send_to_business(self, *, biz: str, skill: str, data: dict, target: str | None = None, message_id: str | None = None, approval_id: str | None = None, request_id: str | None = None) -> dict | str:
        arguments = {"biz": biz, "skill": skill, "data": data, "target": target, "message_id": message_id, "approval_id": approval_id, "request_id": request_id}
        arguments = {k: v for k, v in arguments.items() if v is not None}
        _prepare_send(arguments)
        return self.client.call("send_to_business", arguments)

    @_described
    def get_replies(self, *, thread_id: str, thread_token: str | None = None) -> dict | str:
        arguments = {"thread_id": thread_id, "thread_token": thread_token}
        return self.client.call("get_replies", {k: v for k, v in arguments.items() if v is not None})

    @_described
    def reply_to_business(self, *, thread_id: str, text: str, thread_token: str | None = None, message_id: str | None = None) -> dict | str:
        arguments = {"thread_id": thread_id, "text": text, "thread_token": thread_token, "message_id": message_id}
        return self.client.call("reply_to_business", {k: v for k, v in arguments.items() if v is not None})

    @_described
    def call_business(self, *, number: str, business_name: str, caller_name: str, callback_number: str, need: str, on_behalf_consent: bool, message_id: str, questions: list[str] | None = None, max_seconds: int | None = None, purpose: Literal["information", "message"] | None = None) -> dict | str:
        arguments = {"number": number, "business_name": business_name, "caller_name": caller_name, "callback_number": callback_number, "need": need, "on_behalf_consent": on_behalf_consent, "message_id": message_id, "questions": questions, "max_seconds": max_seconds, "purpose": purpose}
        arguments = {k: v for k, v in arguments.items() if v is not None}
        _validate_call(arguments)
        return self.client.call("call_business", arguments)

    @_described
    def reach_business(self, *, number: str, need: str, caller_name: str, callback_number: str, on_behalf_consent: bool, message_id: str, business_name: str | None = None) -> dict | str:
        arguments = {"number": number, "need": need, "caller_name": caller_name, "callback_number": callback_number, "on_behalf_consent": on_behalf_consent, "message_id": message_id, "business_name": business_name}
        arguments = {k: v for k, v in arguments.items() if v is not None}
        # Like call_business: a direct call still refuses anything but explicit consent; the hosted service checks the rest.
        _explicit_consent(on_behalf_consent)
        return self.client.call("reach_business", arguments)

    @_described
    def get_call_result(self, *, task_id: str) -> dict | str:
        arguments = {"task_id": task_id}
        return self.client.call("get_call_result", {k: v for k, v in arguments.items() if v is not None})

    @_described
    def answer_call_question(self, *, task_id: str, answer: str) -> dict | str:
        arguments = {"task_id": task_id, "answer": answer}
        return self.client.call("answer_call_question", {k: v for k, v in arguments.items() if v is not None})

    @_described
    def get_direct_usage(self) -> dict | str:
        return self.client.call("get_direct_usage", {})

    @_described
    def get_direct_payment(self, *, biz: str, task_id: str) -> dict | str:
        arguments = {"biz": biz, "task_id": task_id}
        return self.client.call("get_direct_payment", {k: v for k, v in arguments.items() if v is not None})

    @_described
    def get_m2m_network(self) -> dict | str:
        return self.client.call("get_m2m_network", {})

    # The request tools below are shown to an agent only with profile="direct".

    @_described
    def open_request(self, *, biz: str, objective: Objective, customer_name: str, callback_number: str) -> dict | str:
        arguments = {"biz": biz, "objective": objective, "customer_name": customer_name, "callback_number": callback_number}
        return self.client.call("open_request", {k: v for k, v in arguments.items() if v is not None})

    @_described
    def get_request(self, *, request_id: str) -> dict | str:
        arguments = {"request_id": request_id}
        return self.client.call("get_request", {k: v for k, v in arguments.items() if v is not None})

    @_described
    def claim_request(self, *, request_id: str, code: str) -> dict | str:
        arguments = {"request_id": request_id, "code": code}
        return self.client.call("claim_request", {k: v for k, v in arguments.items() if v is not None})

    @_described
    def cancel_request(self, *, request_id: str) -> dict | str:
        arguments = {"request_id": request_id}
        return self.client.call("cancel_request", {k: v for k, v in arguments.items() if v is not None})

    @_described
    def check_reply_status(self, *, thread_id: str, after_reply_count: int | None = None) -> dict | str:
        arguments = {"thread_id": thread_id, "after_reply_count": after_reply_count}
        return self.client.call("check_reply_status", {k: v for k, v in arguments.items() if v is not None})
