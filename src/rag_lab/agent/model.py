"""Step 14d: the real model for the agent, through OpenRouter.

``OpenRouterAgentModel`` is the function the loop calls each round: it sends the messages and the
tool menu, and turns the reply into a ``ModelReply`` (a final text, or the tools the model asked for).
It uses the same ``post_chat`` as the answer path, so temporary errors (429, 5xx) are retried and
error messages never contain the request. Like the answer path it sends no temperature.

Not every model supports tools. A model that does not will fail here with OpenRouter's own message
(logged by the API, never shown to the page).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from rag_lab.agent.loop import ModelReply, ToolCall
from rag_lab.config import Settings
from rag_lab.llm.factory import make_http_client
from rag_lab.llm.openrouter import DEFAULT_ATTEMPTS, post_chat

TOOL_CHOICES = ("auto", "required", "none")


class OpenRouterAgentModel:
    """Calls one OpenRouter model with tools. Instances are callable: ``model(messages, tools, tool_choice)``."""

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        max_tokens: int = 4096,
        attempts: int = DEFAULT_ATTEMPTS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.attempts = attempts
        self.sleep = sleep

    def __call__(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], tool_choice: str = "auto") -> ModelReply:
        if tool_choice not in TOOL_CHOICES:
            raise ValueError(f"tool_choice must be one of {TOOL_CHOICES}")
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        body = post_chat(self.client, payload, attempts=self.attempts, sleep=self.sleep)
        return parse_reply(body, self.model)


def parse_reply(body: dict[str, Any], default_model: str) -> ModelReply:
    """Read one chat-completions reply: the text, any tool requests, why it stopped, and the token counts."""
    choice = body["choices"][0]
    message = choice.get("message") or {}
    usage = body.get("usage") or {}
    calls = []
    for raw in message.get("tool_calls") or []:
        function = (raw or {}).get("function") or {}
        arguments = function.get("arguments")
        if not isinstance(arguments, str):                        # some providers send an object instead of JSON text
            arguments = json.dumps(arguments if arguments is not None else {})
        calls.append(ToolCall(id=str((raw or {}).get("id") or ""), name=str(function.get("name") or ""), arguments=arguments))
    finish = str(choice.get("finish_reason") or "")
    return ModelReply(
        content=message.get("content"),
        tool_calls=tuple(calls),
        finish_reason=finish,
        model=body.get("model") or default_model,
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        refused=finish == "content_filter" or bool(message.get("refusal")),
    )


def make_agent_model(settings: Settings, max_tokens: int = 4096) -> tuple[str, OpenRouterAgentModel]:
    """Return ``(label, model)`` for the OpenRouter model in ``settings``. A missing key fails here, with a clear message."""
    client = make_http_client(settings)
    return f"openrouter:{settings.openrouter_model}", OpenRouterAgentModel(client, settings.openrouter_model, max_tokens=max_tokens)
