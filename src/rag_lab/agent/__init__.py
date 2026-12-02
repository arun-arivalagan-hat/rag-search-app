"""The agent: an LLM that chooses which source to search, step by step.

    tools.py    the tool menu the model sees (list_sources, search_source, search_all) and the code
                that checks and runs the model's requests safely (read-only)
    prompt.py   the agent's standing instructions
    loop.py     the bounded loop: ask, run tools, observe, repeat; limits, repeat detection, trace
    model.py    the real model through OpenRouter (tool calling)
    evaluation.py  routing checks: did it pick the right source?

The API route is POST /api/agent (see api/app.py).
"""

from rag_lab.agent.loop import AgentLimits, AgentResult, ModelReply, Step, ToolCall, run_agent
from rag_lab.agent.model import OpenRouterAgentModel, make_agent_model
from rag_lab.agent.tools import Evidence, ToolBox, ToolOutput

__all__ = [
    "AgentLimits",
    "AgentResult",
    "Evidence",
    "ModelReply",
    "OpenRouterAgentModel",
    "Step",
    "ToolBox",
    "ToolCall",
    "ToolOutput",
    "make_agent_model",
    "run_agent",
]
