from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import time
import uuid
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Security
from fastapi.exceptions import RequestValidationError as FastAPIValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from local_agent import gateway
from tf_planner import AuditLog, PlanningError
from tf_public_research import PublicResearchPolicy
from tf_research import ISO_DATE_RE, ResearchCatalog, ResearchUnavailableError
from tf_router import (
    BackendUnavailableError,
    OutputFormat,
    OutputValidationError,
    RequestValidationError,
    ToolCallRecord,
    ToolSpec,
    Turn,
    TurnResult,
    handle_turn,
    subprocess_classifier,
)
from tf_sandbox import SandboxLimits
from tf_strategies import StrategyRegistry

MODEL = "tokenfoundry-1"
MAX_HTTP_BODY_BYTES = 131_072
key = os.environ["TF_API_KEY"]
if len(key) < 32 or not key.isascii():
    raise ValueError("Set a strong TF_API_KEY")


class MaxBodySizeMiddleware:
    """Fail closed with HTTP 413 before buffering oversized HTTP request bodies."""

    def __init__(self, asgi_app, max_bytes: int = MAX_HTTP_BODY_BYTES):
        self.app = asgi_app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def _send_413():
            resp = JSONResponse(
                {
                    "error": {
                        "message": "Request body exceeds size limit",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "413",
                    }
                },
                status_code=413,
            )
            await resp(scope, receive, send)

        for hdr_key, hdr_val in scope.get("headers") or ():
            if hdr_key.lower() == b"content-length":
                try:
                    content_len = int(hdr_val.decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    await _send_413()
                    return
                if content_len < 0 or content_len > self.max_bytes:
                    await _send_413()
                    return

        chunks: list[bytes] = []
        seen = 0
        while True:
            msg = await receive()
            msg_type = msg.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type != "http.request":
                continue
            piece = msg.get("body", b"")
            seen += len(piece)
            if seen > self.max_bytes:
                await _send_413()
                return
            if piece:
                chunks.append(piece)
            if not msg.get("more_body", False):
                break

        full_body = b"".join(chunks)
        sent = False

        async def replay_receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


bearer = Security(HTTPBearer(auto_error=False))


def authenticate(auth=bearer):
    if not auth or not secrets.compare_digest(auth.credentials.encode(), key.encode()):
        raise HTTPException(401, "Invalid API key")


app = FastAPI(title="TokenFoundry local preview", dependencies=[Security(authenticate)])
app.add_middleware(MaxBodySizeMiddleware, max_bytes=MAX_HTTP_BODY_BYTES)
app.state.audit = AuditLog(file_path=os.environ.get("TF_AUDIT_LOG") or None)


@app.exception_handler(FastAPIValidationError)
@app.exception_handler(HTTPException)
async def error(request, exc):
    status = getattr(exc, "status_code", 400)
    return JSONResponse(
        {
            "error": {
                "message": getattr(exc, "detail", "Unsupported request"),
                "type": "server_error" if status >= 500 else "invalid_request_error",
                "param": None,
                "code": str(status),
            }
        },
        status_code=status,
    )


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [
            {"id": MODEL, "object": "model", "created": 0, "owned_by": "tokenfoundry"}
        ],
    }


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class TextPart(Strict):
    type: Literal["text", "input_text", "output_text"]
    text: str = Field(min_length=1, max_length=4096)


class ChatToolCallFunction(Strict):
    name: str = Field(min_length=1, max_length=64)
    arguments: str = Field(min_length=0, max_length=4096)


class ChatAssistantToolCall(Strict):
    id: str = Field(min_length=1, max_length=128)
    type: Literal["function"]
    function: ChatToolCallFunction


class ChatMessage(Strict):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[TextPart] | None = None
    tool_calls: list[ChatAssistantToolCall] | None = None
    tool_call_id: str | None = Field(default=None, min_length=1, max_length=128)


class ChatFunctionDef(Strict):
    name: str = Field(min_length=1, max_length=64)
    description: str | None = Field(default="", max_length=512)
    parameters: dict[str, Any]
    strict: bool | None = False


class ChatTool(Strict):
    type: Literal["function"]
    function: ChatFunctionDef


class ChatToolChoiceFunctionName(Strict):
    name: str = Field(min_length=1, max_length=64)


class ChatToolChoiceNamed(Strict):
    type: Literal["function"]
    function: ChatToolChoiceFunctionName


class ChatJsonSchemaSpec(Strict):
    name: str = Field(min_length=1, max_length=64)
    schema_: dict[str, Any] = Field(alias="schema")
    description: str | None = Field(default=None, max_length=512)
    strict: bool | None = False


class ChatResponseFormatText(Strict):
    type: Literal["text"]


class ChatResponseFormatJsonObject(Strict):
    type: Literal["json_object"]


class ChatResponseFormatJsonSchema(Strict):
    type: Literal["json_schema"]
    json_schema: ChatJsonSchemaSpec


class Chat(Strict):
    model: Literal["tokenfoundry-1"]
    messages: list[ChatMessage] = Field(min_length=1, max_length=32)
    stream: bool = False
    tools: list[ChatTool] | None = Field(default=None, max_length=16)
    tool_choice: (
        Literal["none", "auto", "required"] | ChatToolChoiceNamed | None
    ) = None
    parallel_tool_calls: Literal[False] | None = False
    response_format: (
        ChatResponseFormatText
        | ChatResponseFormatJsonObject
        | ChatResponseFormatJsonSchema
        | None
    ) = None


class ResponseMessageItem(Strict):
    type: Literal["message"] | None = "message"
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[TextPart]
    id: str | None = None
    status: str | None = None


class ResponseFunctionCallItem(Strict):
    type: Literal["function_call"]
    call_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=64)
    arguments: str = Field(min_length=0, max_length=4096)
    id: str | None = None
    status: str | None = None


class ResponseFunctionCallOutputItem(Strict):
    type: Literal["function_call_output"]
    call_id: str = Field(min_length=1, max_length=128)
    output: str = Field(min_length=1, max_length=4096)
    id: str | None = None
    status: str | None = None


class ResponseFunctionTool(Strict):
    type: Literal["function"]
    name: str = Field(min_length=1, max_length=64)
    description: str | None = Field(default="", max_length=512)
    parameters: dict[str, Any]
    strict: bool | None = False


class ResponseToolChoiceNamed(Strict):
    type: Literal["function"]
    name: str = Field(min_length=1, max_length=64)


class ResponseTextFormatText(Strict):
    type: Literal["text"]


class ResponseTextFormatJsonObject(Strict):
    type: Literal["json_object"]


class ResponseTextFormatJsonSchema(Strict):
    type: Literal["json_schema"]
    name: str = Field(min_length=1, max_length=64)
    schema_: dict[str, Any] = Field(alias="schema")
    description: str | None = Field(default=None, max_length=512)
    strict: bool | None = False


class ResponseTextConfig(Strict):
    format: (
        ResponseTextFormatText
        | ResponseTextFormatJsonObject
        | ResponseTextFormatJsonSchema
    )


class Request(Strict):
    model: Literal["tokenfoundry-1"]
    input: (
        str
        | list[
            ResponseFunctionCallItem
            | ResponseFunctionCallOutputItem
            | ResponseMessageItem
        ]
    )
    instructions: str | None = Field(default=None, min_length=1, max_length=4096)
    stream: bool = False
    store: Literal[False] = False
    tools: list[ResponseFunctionTool] | None = Field(default=None, max_length=16)
    tool_choice: (
        Literal["none", "auto", "required"] | ResponseToolChoiceNamed | None
    ) = None
    parallel_tool_calls: Literal[False] | None = False
    text: ResponseTextConfig | None = None


def _local_gateway():
    binary = os.environ.get("TF_BINARY")
    port_raw = os.environ.get("TF_PORT")
    model = os.environ.get("TF_MODEL")
    backend_key = os.environ.get("TF_KEY")
    if not (binary and port_raw and model and backend_key):
        return None
    if not os.path.isabs(binary):
        return None
    try:
        port = int(port_raw)
    except ValueError:
        return None
    if not 1 <= port <= 65535:
        return None
    return gateway(binary, port, model, backend_key, [])


def _local_classifier():
    binary = os.environ.get("TF_CLASSIFIER")
    if not binary or not os.path.isabs(binary):
        return None
    return subprocess_classifier(binary)


def _local_research_catalog():
    path = os.environ.get("TF_RESEARCH_CATALOG")
    if not path:
        return None
    if not os.path.isabs(path):
        raise HTTPException(503, "Approved research catalog unavailable")
    try:
        return ResearchCatalog.from_json_file(path)
    except Exception:  # noqa: BLE001 - fail closed on invalid operator catalog
        raise HTTPException(503, "Approved research catalog unavailable") from None


def _local_public_research_policy():
    path = os.environ.get("TF_PUBLIC_RESEARCH_POLICY")
    if not path:
        return None
    if not os.path.isabs(path):
        raise HTTPException(503, "Approved public research policy unavailable")
    try:
        return PublicResearchPolicy.from_json_file(path)
    except Exception:  # noqa: BLE001 - fail closed on invalid operator policy
        raise HTTPException(503, "Approved public research policy unavailable") from None


def _local_research_cutoff():
    cutoff = os.environ.get("TF_RESEARCH_CUTOFF")
    if not cutoff or not cutoff.strip():
        return None
    val = cutoff.strip()
    if not ISO_DATE_RE.fullmatch(val):
        raise HTTPException(503, "Approved research catalog unavailable")
    return val


def _local_sandbox_limits() -> SandboxLimits | None:
    flag = os.environ.get("TF_ISOLATED_EXECUTION", "1").strip()
    if flag == "0":
        return None
    if flag != "1":
        raise HTTPException(503, "Isolated execution configuration invalid")
    return SandboxLimits(
        wall_seconds=10.0,
        cpu_seconds=5,
        max_memory_bytes=128 * 1024 * 1024,
        max_output_bytes=65536,
    )


def _local_strategy():
    path = os.environ.get("TF_STRATEGY_STORE")
    if not path:
        return None
    if not os.path.isabs(path):
        raise HTTPException(503, "Strategy registry unavailable")
    try:
        return StrategyRegistry(path).active_strategy()
    except Exception:  # noqa: BLE001 - fail closed on invalid operator strategy store
        raise HTTPException(503, "Strategy registry unavailable") from None


def _flatten_content(content: str | list[TextPart] | None) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    return "\n".join(part.text for part in content)


def _route(
    turns: list[Turn],
    *,
    tools: list[ToolSpec] | None = None,
    tool_choice: Any = None,
    output_format: OutputFormat | None = None,
) -> TurnResult:
    try:
        return handle_turn(
            turns,
            tools=tools,
            tool_choice=tool_choice,
            output_format=output_format,
            classifier_scorer=_local_classifier(),
            local_infer=_local_gateway(),
            research_catalog=_local_research_catalog(),
            public_research_policy=_local_public_research_policy(),
            research_cutoff=_local_research_cutoff(),
            sandbox_limits=_local_sandbox_limits(),
            strategy=_local_strategy(),
            audit=app.state.audit,
        )
    except (PlanningError, RequestValidationError) as exc:
        raise HTTPException(400, str(exc)) from None
    except OutputValidationError as exc:
        raise HTTPException(422, str(exc)) from None
    except ResearchUnavailableError:
        raise HTTPException(503, "Approved research source unavailable") from None
    except (
        BackendUnavailableError,
        LookupError,
        KeyError,
        ValueError,
        OSError,
        subprocess.SubprocessError,
        TypeError,
    ):
        raise HTTPException(503, "Local inference unavailable") from None


def _chat_output_format(
    fmt: ChatResponseFormatText
    | ChatResponseFormatJsonObject
    | ChatResponseFormatJsonSchema
    | None,
) -> OutputFormat:
    if fmt is None or isinstance(fmt, ChatResponseFormatText):
        return OutputFormat(kind="text")
    if isinstance(fmt, ChatResponseFormatJsonObject):
        return OutputFormat(kind="json_object")
    return OutputFormat(
        kind="json_schema",
        name=fmt.json_schema.name,
        schema=fmt.json_schema.schema_,
        strict=bool(fmt.json_schema.strict),
    )


def _response_output_format(text_cfg: ResponseTextConfig | None) -> OutputFormat:
    if text_cfg is None or isinstance(text_cfg.format, ResponseTextFormatText):
        return OutputFormat(kind="text")
    if isinstance(text_cfg.format, ResponseTextFormatJsonObject):
        return OutputFormat(kind="json_object")
    return OutputFormat(
        kind="json_schema",
        name=text_cfg.format.name,
        schema=text_cfg.format.schema_,
        strict=bool(text_cfg.format.strict),
    )


@app.post("/v1/chat/completions")
def chat(body: Chat):
    turns: list[Turn] = []
    for msg in body.messages:
        tool_calls = tuple(
            ToolCallRecord(
                call_id=tc.id,
                name=tc.function.name,
                arguments=tc.function.arguments,
            )
            for tc in (msg.tool_calls or [])
        )
        turns.append(
            Turn(
                role=msg.role,
                content=_flatten_content(msg.content),
                tool_calls=tool_calls,
                tool_call_id=msg.tool_call_id,
            )
        )

    tool_specs = [
        ToolSpec(
            name=t.function.name,
            description=t.function.description or "",
            parameters=t.function.parameters,
            strict=bool(t.function.strict),
        )
        for t in (body.tools or [])
    ]
    raw_choice: Any = (
        body.tool_choice.model_dump()
        if isinstance(body.tool_choice, ChatToolChoiceNamed)
        else body.tool_choice
    )
    result = _route(
        turns,
        tools=tool_specs,
        tool_choice=raw_choice,
        output_format=_chat_output_format(body.response_format),
    )

    common = {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "created": int(time.time()),
        "model": MODEL,
    }
    if not body.stream:
        if result.kind == "tool_call" and result.tool_call is not None:
            tc = result.tool_call
            return dict(
                **common,
                object="chat.completion",
                choices=[
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": tc.call_id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments,
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            )
        return dict(
            **common,
            object="chat.completion",
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "finish_reason": "stop",
                }
            ],
        )

    def events():
        if result.kind == "tool_call" and result.tool_call is not None:
            tc = result.tool_call
            yield "data: " + json.dumps(
                dict(
                    **common,
                    object="chat.completion.chunk",
                    choices=[
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": tc.call_id,
                                        "type": "function",
                                        "function": {"name": tc.name, "arguments": ""},
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                )
            ) + "\n\n"
            for i in range(0, len(tc.arguments), 64):
                yield "data: " + json.dumps(
                    dict(
                        **common,
                        object="chat.completion.chunk",
                        choices=[
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {
                                                "arguments": tc.arguments[i : i + 64]
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    )
                ) + "\n\n"
            yield "data: " + json.dumps(
                dict(
                    **common,
                    object="chat.completion.chunk",
                    choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                )
            ) + "\n\n"
            yield "data: [DONE]\n\n"
            return

        text = result.text
        for delta in (
            [{"role": "assistant"}]
            + [{"content": text[i : i + 64]} for i in range(0, len(text), 64)]
            + [{}]
        ):
            chunk = dict(
                **common,
                object="chat.completion.chunk",
                choices=[
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": None if delta else "stop",
                    }
                ],
            )
            yield "data: " + json.dumps(chunk) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


def _sse_event(payload: dict[str, Any]) -> str:
    return f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n"


@app.post("/v1/responses")
def respond(body: Request):
    turns: list[Turn] = []
    if body.instructions:
        turns.append(Turn(role="system", content=body.instructions))

    if isinstance(body.input, str):
        if not 1 <= len(body.input) <= 4096:
            raise HTTPException(400, "Input length out of bounds")
        turns.append(Turn(role="user", content=body.input))
    else:
        if not 1 <= len(body.input) <= 32:
            raise HTTPException(400, "Input must contain 1 to 32 items")
        for item in body.input:
            if isinstance(item, ResponseMessageItem):
                turns.append(
                    Turn(role=item.role, content=_flatten_content(item.content))
                )
            elif isinstance(item, ResponseFunctionCallItem):
                turns.append(
                    Turn(
                        role="assistant",
                        content=None,
                        tool_calls=(
                            ToolCallRecord(
                                call_id=item.call_id,
                                name=item.name,
                                arguments=item.arguments,
                            ),
                        ),
                    )
                )
            elif isinstance(item, ResponseFunctionCallOutputItem):
                turns.append(
                    Turn(
                        role="tool",
                        tool_call_id=item.call_id,
                        content=item.output,
                    )
                )

    tool_specs = [
        ToolSpec(
            name=t.name,
            description=t.description or "",
            parameters=t.parameters,
            strict=bool(t.strict),
        )
        for t in (body.tools or [])
    ]
    raw_choice: Any = (
        body.tool_choice.model_dump()
        if isinstance(body.tool_choice, ResponseToolChoiceNamed)
        else body.tool_choice
    )
    result = _route(
        turns,
        tools=tool_specs,
        tool_choice=raw_choice,
        output_format=_response_output_format(body.text),
    )

    resp_id = "resp_" + uuid.uuid4().hex
    created_at = int(time.time())
    echoed_tools = [t.model_dump() for t in (body.tools or [])]
    echoed_choice = (
        raw_choice if raw_choice is not None else ("auto" if echoed_tools else "none")
    )

    def _envelope(status: str, output: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "model": MODEL,
            "status": status,
            "output": output,
            "tools": echoed_tools,
            "tool_choice": echoed_choice,
            "parallel_tool_calls": False,
            "store": False,
            "error": None,
            "incomplete_details": None,
            "instructions": body.instructions,
            "metadata": {},
            "temperature": None,
            "top_p": None,
        }

    if result.kind == "tool_call" and result.tool_call is not None:
        tc = result.tool_call
        fc_id = "fc_" + uuid.uuid4().hex
        completed_item = {
            "type": "function_call",
            "id": fc_id,
            "call_id": tc.call_id,
            "name": tc.name,
            "arguments": tc.arguments,
            "status": "completed",
        }
        completed_resp = _envelope("completed", [completed_item])
        if not body.stream:
            return completed_resp

        def fc_events():
            seq = 0
            yield _sse_event(
                {
                    "type": "response.created",
                    "sequence_number": seq,
                    "response": _envelope("in_progress", []),
                }
            )
            seq += 1
            yield _sse_event(
                {
                    "type": "response.output_item.added",
                    "sequence_number": seq,
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": fc_id,
                        "call_id": tc.call_id,
                        "name": tc.name,
                        "arguments": "",
                        "status": "in_progress",
                    },
                }
            )
            seq += 1
            for i in range(0, len(tc.arguments), 64):
                yield _sse_event(
                    {
                        "type": "response.function_call_arguments.delta",
                        "sequence_number": seq,
                        "item_id": fc_id,
                        "output_index": 0,
                        "delta": tc.arguments[i : i + 64],
                    }
                )
                seq += 1
            yield _sse_event(
                {
                    "type": "response.function_call_arguments.done",
                    "sequence_number": seq,
                    "item_id": fc_id,
                    "output_index": 0,
                    "arguments": tc.arguments,
                }
            )
            seq += 1
            yield _sse_event(
                {
                    "type": "response.output_item.done",
                    "sequence_number": seq,
                    "output_index": 0,
                    "item": completed_item,
                }
            )
            seq += 1
            yield _sse_event(
                {
                    "type": "response.completed",
                    "sequence_number": seq,
                    "response": completed_resp,
                }
            )

        return StreamingResponse(fc_events(), media_type="text/event-stream")

    text = result.text
    msg_id = "msg_" + uuid.uuid4().hex
    part = {"type": "output_text", "text": text, "annotations": []}
    completed_msg = {
        "type": "message",
        "id": msg_id,
        "status": "completed",
        "role": "assistant",
        "content": [part],
    }
    completed_resp = _envelope("completed", [completed_msg])
    if not body.stream:
        return completed_resp

    def text_events():
        seq = 0
        yield _sse_event(
            {
                "type": "response.created",
                "sequence_number": seq,
                "response": _envelope("in_progress", []),
            }
        )
        seq += 1
        yield _sse_event(
            {
                "type": "response.output_item.added",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": msg_id,
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            }
        )
        seq += 1
        yield _sse_event(
            {
                "type": "response.content_part.added",
                "sequence_number": seq,
                "item_id": msg_id,
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            }
        )
        seq += 1
        for i in range(0, len(text), 64):
            yield _sse_event(
                {
                    "type": "response.output_text.delta",
                    "sequence_number": seq,
                    "item_id": msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": text[i : i + 64],
                    "logprobs": [],
                }
            )
            seq += 1
        yield _sse_event(
            {
                "type": "response.output_text.done",
                "sequence_number": seq,
                "item_id": msg_id,
                "output_index": 0,
                "content_index": 0,
                "text": text,
                "logprobs": [],
            }
        )
        seq += 1
        yield _sse_event(
            {
                "type": "response.content_part.done",
                "sequence_number": seq,
                "item_id": msg_id,
                "output_index": 0,
                "content_index": 0,
                "part": part,
            }
        )
        seq += 1
        yield _sse_event(
            {
                "type": "response.output_item.done",
                "sequence_number": seq,
                "output_index": 0,
                "item": completed_msg,
            }
        )
        seq += 1
        yield _sse_event(
            {
                "type": "response.completed",
                "sequence_number": seq,
                "response": completed_resp,
            }
        )

    return StreamingResponse(text_events(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(sys.argv[1]),
        access_log=False,
        log_level="warning",
        limit_concurrency=16,
    )
