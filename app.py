import traceback
from contextlib import asynccontextmanager
from typing import Optional, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from token_tracker import get_total_tool_tokens, add_tool_tokens
from skill_manager import skill_manager
from financial_planner_agent import run_planner


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(lifespan=lifespan)


def _extract_output(result) -> str:
    """Extract final text from a pydantic-ai RunResult, falling back to last model message."""
    if result.output:
        return str(result.output)
    # Walk messages in reverse to find the last model text response
    for msg in reversed(result.all_messages()):
        role = getattr(msg, "role", None)
        if role == "model" or role == "assistant":
            parts = getattr(msg, "parts", []) or getattr(msg, "content", [])
            if isinstance(parts, str):
                return parts
            for part in parts:
                text = getattr(part, "content", None) or getattr(part, "text", None)
                if text and isinstance(text, str):
                    return text
    return ""

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory session store ───────────────────────────────────────────────────

session_histories: Dict[str, List] = {}
session_skills: Dict[str, dict] = {}


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "stockstory-mcp"}


# ── Request models ────────────────────────────────────────────────────────────

class MessageRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"

class MorningNoteRequest(BaseModel):
    user_name: Optional[str] = "advisor"


# ── Morning notes shortcut ────────────────────────────────────────────────────

@app.post("/api/morning-notes")
async def get_morning_notes(request: MorningNoteRequest):
    try:
        skill = skill_manager.get_skill_for_message("/morning-note")
        if not skill:
            raise HTTPException(status_code=500, detail="Morning note skill not found")
        result = await run_planner("Generate today's morning note", [], skill, is_followup=False)
        return {"success": True, "data": {"output": _extract_output(result)}}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ── Main message handler ──────────────────────────────────────────────────────

@app.post("/process_message")
async def handle_agent_request(request: MessageRequest):
    user_message = request.message.strip()
    session_id = request.session_id or "default"

    if not user_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        history = session_histories.get(session_id, [])

        # 1. Known skill command
        matched_skill = skill_manager.get_skill_for_message(user_message)
        if matched_skill:
            session_skills[session_id] = matched_skill
            result = await run_planner(user_message, history, matched_skill, is_followup=False)
            session_histories[session_id] = result.all_messages()
            output_text = _extract_output(result)

        # 2. Unknown slash command
        elif user_message.startswith("/"):
            available = ", ".join(skill_manager.skills.keys()) or "None"
            return {"output": f"Unknown skill command. Available skills: {available}"}

        # 3. Follow-up to active skill session
        elif session_skills.get(session_id):
            active_skill = session_skills[session_id]
            result = await run_planner(user_message, history, active_skill, is_followup=True)
            session_histories[session_id] = result.all_messages()
            output_text = _extract_output(result)

        # 4. No context — prompt for a skill command
        else:
            return {"output": "Please use a skill command (e.g. /morning-note) to get started."}

        return {"output": output_text}

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ── Reset session ─────────────────────────────────────────────────────────────

@app.post("/reset_session")
async def reset_session(request: MessageRequest):
    session_id = request.session_id or "default"
    session_histories.pop(session_id, None)
    session_skills.pop(session_id, None)
    return {"status": "ok", "message": f"Session '{session_id}' reset."}
