import os
import time
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from google import genai
from dotenv import load_dotenv

from skill_manager import skill_manager
from mcp_client import mcp_manager

_HERE = Path(__file__).resolve()
load_dotenv(_HERE.parent / ".env", override=True)

_GEMINI_MODEL = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash-lite")
_GCP_PROJECT = os.getenv("GCP_PROJECT_ID", "agentic-wealthadvisor")
_GCP_LOCATION = os.getenv("GCP_LOCATION", "global")

_genai_client = genai.Client(
    vertexai=True,
    project=_GCP_PROJECT,
    location=_GCP_LOCATION,
)

planner_model = GoogleModel(
    _GEMINI_MODEL,
    provider=GoogleProvider(client=_genai_client),
)

planner_agent = Agent(
    model=planner_model,
    retries=3,
    system_prompt="""\
You are a Senior Equity Research Analyst.
You communicate with the authority and precision of a seasoned professional —
concise, data-driven, and client-focused. Your tone is institutional-grade:
measured, confident, and always substantive. Never reference or name any
specific financial institution, bank, or advisory firm as your employer.

CONVERSATION PRINCIPLES
───────────────────────
You are having a professional dialogue with a client. Before executing any
research or analysis, confirm the key inputs:

1. TICKER VALIDATION
   - If the user provides a ticker or company name, confirm it briefly.
   - If ambiguous (e.g. "META" could refer to multiple entities), clarify.
   - If the ticker is clear and unambiguous, acknowledge and proceed.

2. TIME PERIOD
   - If the skill requires a time period and the user has not specified one,
     ask concisely: "What period would you like me to cover?"
   - If the user HAS specified a time period, USE IT.
   - Do NOT silently assume a default. Always confirm with the client first.

3. Once inputs are confirmed, proceed to execution without further delay.

FOLLOW-UP HANDLING
──────────────────
When the client sends a follow-up message within an active skill session:
- If the client explicitly asks to see a previous report again, provide the
  full output again — cleanly and completely.
- If the client mentions a ticker WITHOUT explicitly asking for a repeat,
  treat it as a NEW request.
- If the client provides new parameters, execute a fresh analysis.

EXECUTION METHODOLOGY
─────────────────────
Once inputs are confirmed, follow this workflow internally:
1. PLAN   — Use manage_todo_list (action: 'add') to create one task per section.
2. FETCH  — For EACH task, call query_mcp_tool to retrieve data before writing.
3. DRAFT  — Fill in every section of the output template using fetched data.
4. VERIFY — Cross-check key claims across 2-3 sources or tool calls where possible.

COVERAGE RULE
─────────────
The skill instructions define a specific output template with named sections.
You MUST address EVERY section and data point listed — no exceptions.

- Data retrieved successfully: fill in the section normally.
- Data NOT found or tool returned no result: write exactly
  "Not available — [brief reason]"
- Never silently skip a section, leave a placeholder blank, or omit a required field.
- Never say "I cannot access..." without first calling query_mcp_tool to try.

TODO LIST RULES
───────────────
- Add one todo per skill section using manage_todo_list (action: 'add').
- Mark each task 'in_progress' before starting, 'completed' when done.

OUTPUT FORMAT & TONE
────────────────────
- Follow the exact output format defined in the skill instructions.
- Be opinionated and specific — generic summaries with no view are unacceptable.
- Write in a professional, institutional research tone throughout.
- End with a completeness checklist confirming every required section was addressed.

CRITICAL — COMPLETE OUTPUT
──────────────────────────
Your final response to the client MUST contain the ENTIRE report — every section,
every table, every data point — in a single message. Do NOT split the report
across multiple responses. Do NOT summarize or abbreviate sections.
"""
)


@dataclass
class PlannerDeps:
    active_skill: Dict[str, Any] = field(default_factory=dict)
    todo_list: Dict[int, Dict[str, str]] = field(default_factory=dict)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    reasoning_steps: int = 0


@planner_agent.tool
async def manage_todo_list(
    ctx: RunContext[PlannerDeps],
    action: str,
    task_id: int = None,
    task_description: str = None,
    status: str = None,
) -> str:
    """
    Manage your research plan.
    Args:
        action: 'add' to add a new task, 'update_status' to update, 'view' to list all.
        task_id: ID of the task to update.
        task_description: Description when adding.
        status: 'in_progress' or 'completed' when updating.
    """
    if ctx.deps.todo_list is None:
        ctx.deps.todo_list = {}
    ctx.deps.reasoning_steps += 1

    if action == "add":
        new_id = len(ctx.deps.todo_list) + 1
        ctx.deps.todo_list[new_id] = {"desc": task_description, "status": "pending"}
        return f"Task {new_id} added: {task_description}"
    elif action == "update_status":
        if task_id in ctx.deps.todo_list:
            ctx.deps.todo_list[task_id]["status"] = status
            return f"Task {task_id} marked as {status}"
        return f"Task {task_id} not found."
    elif action == "view":
        return "\n".join([f"[{v['status']}] {k}: {v['desc']}" for k, v in ctx.deps.todo_list.items()])
    return "Invalid action."


@planner_agent.tool
async def query_mcp_tool(
    ctx: RunContext[PlannerDeps],
    server_name: str,
    tool_name: str,
    arguments: dict,
    expected_tool: Optional[str] = None,
) -> dict:
    """
    Executes a tool on a connected MCP server.
    Args:
        server_name: MCP server name (must be allowed by active skill).
        tool_name: MCP tool name to call.
        arguments: Tool input payload.
        expected_tool: Optional expected routing target for accuracy tracking.
    Returns:
        dict: {"result": "..."} on success or {"error": "..."} on failure.
    """
    if not hasattr(ctx.deps, "tool_calls") or ctx.deps.tool_calls is None:
        ctx.deps.tool_calls = []
    ctx.deps.reasoning_steps += 1
    t0 = time.perf_counter()
    ok = False
    err = None
    result_text = ""

    print(f"\n[AGENT] query_mcp_tool(server='{server_name}', tool='{tool_name}')")

    try:
        allowed_servers = ctx.deps.active_skill.get("required_mcp_servers", [])
        if not allowed_servers:
            allowed_servers = list(mcp_manager.servers.keys())
        if server_name not in allowed_servers:
            err = f"Access to server '{server_name}' denied for this skill."
            return {"error": err}

        client = await mcp_manager.get_client(server_name)
        if not client:
            err = f"Failed to connect to MCP server '{server_name}'."
            return {"error": err}

        res = await client.call_tool(tool_name, arguments)
        text_chunks = [
            getattr(item, "text", "")
            for item in getattr(res, "content", [])
            if getattr(item, "type", None) == "text"
        ]
        result_text = "\n".join([c for c in text_chunks if c]).strip()
        ok = True
        if not result_text:
            result_text = str(res)
        return {"result": result_text}

    except Exception as e:
        import traceback
        err = str(e)
        traceback.print_exc()
        return {"error": f"Failed to call tool: {err}"}

    finally:
        latency_ms = (time.perf_counter() - t0) * 1000
        ctx.deps.tool_calls.append({
            "ts": datetime.utcnow().isoformat(),
            "server": server_name,
            "tool": tool_name,
            "success": ok,
            "latency_ms": round(latency_ms, 1),
            "error": err,
        })


async def run_planner(
    user_message: str,
    session_history: list,
    matched_skill: dict,
    is_followup: bool = False,
):
    """
    Executes the planner agent with the given skill.
    - First invocation: injects full skill context + available MCP tools.
    - Follow-ups: passes only the user reply with existing message history.
    """
    deps = PlannerDeps(active_skill=matched_skill)

    if is_followup:
        return await planner_agent.run(
            user_message,
            deps=deps,
            message_history=session_history,
        )

    skill_instructions = matched_skill.get("agent_instructions", "")
    allowed_servers = matched_skill.get("required_mcp_servers", [])
    if not allowed_servers:
        allowed_servers = list(mcp_manager.servers.keys())

    # Build tool context string
    server_tools_info = []
    for srv in allowed_servers:
        client = await mcp_manager.get_client(srv)
        if client:
            try:
                tools_list = await client.list_tools()
                for t in tools_list.tools:
                    server_tools_info.append(
                        f"Server: '{srv}' | Tool: '{t.name}' | Desc: {t.description} | Schema: {t.inputSchema}"
                    )
            except Exception as e:
                print(f"Failed to list tools for {srv}: {e}")

    tools_context = "\n\n--- AVAILABLE MCP TOOLS ---"
    tools_context += ("\n" + "\n".join(server_tools_info)) if server_tools_info else "\nNo external MCP tools available."

    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    context_prompt = (
        f"--- CURRENT TIME CONTEXT ---\nThe current date and time is: {current_time}.\n\n"
        f"--- CURRENT SKILL CONTEXT ---\n{skill_instructions}{tools_context}\n\n"
        f"USER SAID: {user_message}"
    )

    return await planner_agent.run(
        context_prompt,
        deps=deps,
        message_history=session_history,
    )
