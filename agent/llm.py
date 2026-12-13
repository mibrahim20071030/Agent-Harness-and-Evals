"""The one place that calls a model: a thin wrapper around the Bedrock Converse API.

Request and response shapes follow the Converse API reference and the structured output
guide (docs.aws.amazon.com/bedrock, checked 2026-12-06).
"""

import copy
import json
from dataclasses import dataclass

import boto3
from botocore.config import Config

from agent.config import ModelSpec

REGION = "us-east-1"


@dataclass
class ModelReply:
    message: dict  # the whole assistant message, reasoning blocks included, unchanged
    stop_reason: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cache_read_tokens: int = 0  # Converse reports cached prompt tokens separately
    cache_write_tokens: int = 0


def make_client():
    """A Bedrock runtime client. total_max_attempts counts the first try, so 4 means 3 retries."""
    config = Config(read_timeout=300, retries={"mode": "adaptive", "total_max_attempts": 4})
    return boto3.client("bedrock-runtime", region_name=REGION, config=config)


def build_request(
    spec: ModelSpec,
    system: str,
    messages: list,
    tools: list,
    output_schema: dict | None = None,
    force_tool: bool = False,
) -> dict:
    """The keyword arguments for client.converse.

    output_schema, if given, is {"name": ..., "schema": <JSON schema as a dict>}.
    force_tool makes the model request at least one tool and write no text. The ToolChoice API page does not say
    which models support it; tried with Ergo and Mistral Large 3 on 2026-12-12, 10 of 10 replies were tool calls.
    Once the messages hold toolUse or toolResult blocks, Converse needs the tool list too.
    """
    if not tools and _has_tool_blocks(messages):
        raise ValueError("messages hold toolUse/toolResult blocks, so the tool list must be passed")
    if force_tool and not tools:
        raise ValueError("force_tool needs at least one tool")
    request = {
        "modelId": spec.model_id,
        "system": [{"text": system}],
        "messages": messages,
        "inferenceConfig": {"maxTokens": spec.max_tokens},
    }
    if spec.temperature is not None:
        request["inferenceConfig"]["temperature"] = spec.temperature
    if tools:  # Converse refuses an empty tool list
        request["toolConfig"] = {"tools": tools}
    if force_tool:
        request["toolConfig"]["toolChoice"] = {"any": {}}
    if spec.extra:
        request["additionalModelRequestFields"] = copy.deepcopy(spec.extra)  # never share the setting
    output_config = {}
    if spec.effort:
        output_config["effort"] = spec.effort
    if output_schema:
        output_config["textFormat"] = {
            "type": "json_schema",
            "structure": {
                "jsonSchema": {"name": output_schema["name"], "schema": json.dumps(output_schema["schema"])}
            },
        }
    if output_config:
        request["outputConfig"] = output_config
    return request


def call_model(
    client,
    spec: ModelSpec,
    system: str,
    messages: list,
    tools: list,
    output_schema: dict | None = None,
    force_tool: bool = False,
) -> ModelReply:
    """Send one Converse request and read the reply. Bedrock errors are not caught here."""
    response = client.converse(**build_request(spec, system, messages, tools, output_schema, force_tool))
    return ModelReply(
        message=response["output"]["message"],
        stop_reason=response["stopReason"],
        input_tokens=response["usage"]["inputTokens"],
        output_tokens=response["usage"]["outputTokens"],
        latency_ms=response["metrics"]["latencyMs"],
        cache_read_tokens=response["usage"].get("cacheReadInputTokens", 0),
        cache_write_tokens=response["usage"].get("cacheWriteInputTokens", 0),
    )


def _has_tool_blocks(messages: list) -> bool:
    return any("toolUse" in block or "toolResult" in block for message in messages for block in message["content"])


def tool_requests(reply: ModelReply) -> list[dict]:
    """The toolUse part of each content block that asks for a tool, in order."""
    return [block["toolUse"] for block in reply.message["content"] if "toolUse" in block]
