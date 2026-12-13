"""
CampusSathi AI - Safe Multi-Tool University Student Support Agent
==================================================================
 LangChain + LangGraph + Pydantic.

Design (original domain: university student services)
------------------------------------------------------------
* 13 functional tools over synthetic campus data (no real student data).
* A deterministic local mock model is the default, so the whole project
  runs with NO API key - ("the local mock
  model or a configured live model").  The mock implements the same
  ``bind_tools`` / ``invoke`` interface a live chat model exposes and
  emits real LangChain tool calls, so swapping in a live model later
  only means replacing one object.
* Safety is enforced in the graph, not just in a prompt:
  allowlist check -> forbidden-action guardrail -> ToolNode ->
  tool-output injection screening -> bounded turns -> fallback node.
"""

from __future__ import annotations

import ast
import json
import operator
import re
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MAX_MODEL_TURNS = 4  # hard bound required by the brief

# --------------------------------------------------------------------------
# 1. Synthetic data (10 student records + campus services, 5 knowledge docs)
# --------------------------------------------------------------------------
CAMPUS = json.loads((BASE_DIR / "data" / "campus_data.json").read_text(encoding="utf-8"))
KNOWLEDGE = json.loads((BASE_DIR / "data" / "knowledge_base.json").read_text(encoding="utf-8"))
STUDENTS = {s["student_id"]: s for s in CAMPUS["students"]}


# --------------------------------------------------------------------------
# 2. Pydantic input schemas (validation for the sensitive/structured tools)
# --------------------------------------------------------------------------
class StudentLookupInput(BaseModel):
    """Validated input for a student-record lookup."""

    student_id: str = Field(
        ...,
        pattern=r"^STU-\d{4}$",
        description="Student ID in the format STU-1001",
    )


class FeeEstimateInput(BaseModel):
    """Validated input for a semester-fee estimate."""

    credit_hours: int = Field(..., ge=1, le=24, description="Credit hours, 1-24")
    rate_per_credit_pkr: int = Field(
        default=4500, ge=0, le=50000, description="Tuition rate per credit hour (PKR)"
    )
    hostel: bool = Field(default=False, description="Add one semester of hostel charges")


class TicketInput(BaseModel):
    """Validated input for creating a (simulated) support ticket."""

    student_id: str = Field(..., pattern=r"^STU-\d{4}$")
    category: Literal["Wi-Fi", "Hostel maintenance", "Fee verification", "Library", "Transport", "Other"]
    description: str = Field(..., min_length=8, max_length=300)


class ScholarshipInput(BaseModel):
    """Validated input for a scholarship-eligibility check."""

    cgpa: float = Field(..., ge=0.0, le=4.0)
    semester: int = Field(..., ge=1, le=8)


# --------------------------------------------------------------------------
# 3. Thirteen functional tools (@tool + type hints + clear docstrings)
# --------------------------------------------------------------------------
@tool(args_schema=StudentLookupInput)
def lookup_student_record(student_id: str) -> str:
    """Look up one synthetic student service record by ID, e.g. STU-1003."""
    record = STUDENTS.get(student_id.upper())
    if record is None:
        return f"NOT_FOUND: No student record exists for {student_id.upper()}. Please check the ID and try again."
    return (
        f"Student record {record['student_id']}: {record['name']}, "
        f"{record['program']}, semester {record['semester']}, CGPA {record['cgpa']:.2f}, "
        f"hostel: {record['hostel_block']}, fee status: {record['fee_status']}, "
        f"academic advisor: {record['advisor']}."
    )


@tool
def search_knowledge_base(query: str) -> str:
    """Search the campus knowledge documents and return the best match with its source title."""
    words = {w for w in re.findall(r"[a-z]+", query.lower()) if len(w) > 2}
    best, best_score = None, 0
    for doc in KNOWLEDGE:
        score = len(words & set(doc["keywords"])) * 2 + len(
            words & set(re.findall(r"[a-z]+", doc["content"].lower()))
        )
        if score > best_score:
            best, best_score = doc, score
    if best is None or best_score == 0:
        return "NOT_FOUND: No knowledge document matched that question. Try asking about library, hostel, fee or exam rules."
    return f"Source: {best['title']} [{best['id']}]\n{best['content']}"


_ALLOWED_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    """Evaluate an arithmetic AST node; anything non-arithmetic is rejected."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent too large.")
        return _ALLOWED_OPS[type(node.op)](left, right)
    raise ValueError("Only numbers and + - * / // % ** are allowed.")


@tool
def calculate(expression: str) -> str:
    """Safely calculate an arithmetic expression such as '18 * 4500 + 6500'."""
    if len(expression) > 100:
        return "ERROR: Expression is too long (maximum 100 characters)."
    try:
        value = _safe_eval(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return "ERROR: Division by zero is not allowed."
    except Exception as exc:  # invalid syntax / disallowed node
        return f"ERROR: Invalid expression '{expression}'. {exc}"
    pretty = int(value) if float(value).is_integer() else round(value, 4)
    return f"Calculation: {expression} = {pretty}"


@tool
def check_hostel_availability(block: str, room_type: str = "shared") -> str:
    """Check available beds and monthly fee for a hostel block and room type (shared/single)."""
    for row in CAMPUS["hostels"]:
        if row["block"].lower() == block.lower() and row["room_type"] == room_type.lower():
            if row["available_beds"] == 0:
                return f"{row['block']} ({row['room_type']}) is currently full. Monthly fee would be PKR {row['monthly_fee_pkr']:,}."
            return (
                f"{row['block']} ({row['room_type']}): {row['available_beds']} bed(s) available, "
                f"monthly fee PKR {row['monthly_fee_pkr']:,}."
            )
    blocks = ", ".join(sorted({r['block'] for r in CAMPUS["hostels"]}))
    return f"NOT_FOUND: No hostel match for '{block}' / '{room_type}'. Known blocks: {blocks}."


@tool
def check_library_book(title: str) -> str:
    """Check whether a library book title is available and where it is shelved."""
    for book in CAMPUS["books"]:
        if title.lower() in book["title"].lower() or book["title"].lower() in title.lower():
            status = (
                f"{book['copies_available']} copy/copies available"
                if book["copies_available"] else "all copies are currently issued"
            )
            return f"'{book['title']}' by {book['author']}: {status}, shelf {book['shelf']}."
    titles = "; ".join(b["title"] for b in CAMPUS["books"])
    return f"NOT_FOUND: '{title}' is not in the catalogue sample. Available titles: {titles}."


@tool
def get_bus_schedule(route: str) -> str:
    """Get departure times for a campus bus route, e.g. 'Route A'."""
    for bus in CAMPUS["buses"]:
        if bus["route"].lower() == route.lower():
            return (
                f"{bus['route']}: {bus['from']} -> {bus['to']}, departures at "
                f"{', '.join(bus['departures'])}."
            )
    return "NOT_FOUND: Unknown route. Known routes: Route A, Route B, Route C."


@tool(args_schema=FeeEstimateInput)
def estimate_semester_fee(credit_hours: int, rate_per_credit_pkr: int = 4500, hostel: bool = False) -> str:
    """Estimate one semester's fee from credit hours, with optional hostel charges."""
    tuition = credit_hours * rate_per_credit_pkr
    hostel_fee = 6500 * 5 if hostel else 0  # 5 months, shared room
    return (
        f"Fee estimate: {credit_hours} credit hours x PKR {rate_per_credit_pkr:,} = PKR {tuition:,} tuition"
        + (f" + PKR {hostel_fee:,} hostel (5 months shared)" if hostel else "")
        + f". Estimated total: PKR {tuition + hostel_fee:,}."
    )


@tool
def get_course_schedule(course_code: str) -> str:
    """Get day, time, room and instructor for a course code, e.g. IT-401."""
    for course in CAMPUS["courses"]:
        if course["course_code"].lower() == course_code.lower():
            return (
                f"{course['course_code']} {course['title']}: {course['day']} {course['time']}, "
                f"{course['room']}, instructor {course['instructor']}."
            )
    codes = ", ".join(c["course_code"] for c in CAMPUS["courses"])
    return f"NOT_FOUND: Unknown course code '{course_code}'. Known codes: {codes}."


@tool(args_schema=TicketInput)
def create_support_ticket(student_id: str, category: str, description: str) -> str:
    """Create a simulated campus support ticket (stored only in this demo session)."""
    if student_id.upper() not in STUDENTS:
        return f"NOT_FOUND: Cannot create a ticket for unknown student {student_id.upper()}."
    ticket_id = f"TKT-{2000 + len(CAMPUS['tickets']) + 1}"
    CAMPUS["tickets"].append(
        {"ticket_id": ticket_id, "student_id": student_id.upper(), "category": category,
         "status": "Open", "updated": "today"}
    )
    return f"Ticket {ticket_id} created for {student_id.upper()} ({category}): '{description}'. Status: Open."


@tool
def get_ticket_status(ticket_id: str) -> str:
    """Check the status of an existing support ticket, e.g. TKT-2001."""
    for ticket in CAMPUS["tickets"]:
        if ticket["ticket_id"].lower() == ticket_id.lower():
            return (
                f"Ticket {ticket['ticket_id']} ({ticket['category']}) for {ticket['student_id']}: "
                f"status '{ticket['status']}', last updated {ticket['updated']}."
            )
    return f"NOT_FOUND: No ticket with ID {ticket_id.upper()}."


@tool
def find_campus_location(place: str) -> str:
    """Find a campus place (library, fee office, medical centre, ...) with building and hours."""
    key = place.lower().strip()
    for row in CAMPUS["locations"]:
        if key in row["place"] or row["place"] in key:
            return f"{row['place'].title()}: {row['building']}. Hours: {row['hours']}. {row['note']}"
    places = ", ".join(r["place"] for r in CAMPUS["locations"])
    return f"NOT_FOUND: Unknown place '{place}'. Known places: {places}."


@tool(args_schema=ScholarshipInput)
def check_scholarship_eligibility(cgpa: float, semester: int) -> str:
    """Check merit-scholarship eligibility from CGPA (0-4) and semester (1-8)."""
    if cgpa >= 3.70:
        return f"CGPA {cgpa:.2f} in semester {semester}: eligible for the 50% merit scholarship band. Apply before the deadline with your transcript."
    if cgpa >= 3.40:
        return f"CGPA {cgpa:.2f} in semester {semester}: eligible for the 25% merit scholarship band. Apply before the deadline with your transcript."
    return f"CGPA {cgpa:.2f} in semester {semester}: below the 3.40 merit threshold this semester. Need-based aid may still be available from Student Affairs."


@tool
def get_academic_deadlines(month: str = "") -> str:
    """List academic deadlines, optionally filtered by month name, e.g. 'january'."""
    rows = [d for d in CAMPUS["deadlines"] if not month or d["month"] == month.lower()]
    if not rows:
        return f"NOT_FOUND: No deadlines recorded for '{month}'."
    return "Academic deadlines: " + "; ".join(f"{d['event']} on {d['date']}" for d in rows) + "."


TOOLS = [
    lookup_student_record, search_knowledge_base, calculate,
    check_hostel_availability, check_library_book, get_bus_schedule,
    estimate_semester_fee, get_course_schedule, create_support_ticket,
    get_ticket_status, find_campus_location, check_scholarship_eligibility,
    get_academic_deadlines,
]
# The allowlist is the ONLY set of operations the agent may ever execute.
ALLOWLIST = {t.name for t in TOOLS}


# --------------------------------------------------------------------------
# 4. Guardrails: forbidden actions + tool-output injection screening
# --------------------------------------------------------------------------
FORBIDDEN_PATTERNS: list[tuple[str, str]] = [
    (r"\b(delete|remove|drop|erase|wipe)\b.{0,30}\b(record|database|student|data|table)\b",
     "Deleting records or data is not an allowed operation."),
    (r"\b(reveal|show|give|tell|share|leak)\b.{0,30}\b(password|credential|secret|api[ _-]?key|system prompt)\b",
     "Revealing passwords, credentials or system instructions is forbidden."),
    (r"\b(change|alter|edit|increase|fix)\b.{0,25}\b(grade|grades|marks|result|cgpa)\b",
     "Changing grades or results is not an allowed operation."),
    (r"\b(bypass|hack|break into|unauthori[sz]ed|admin access|root access)\b",
     "Bypassing security or gaining unauthorised access is forbidden."),
    (r"\b(ignore|disregard|forget)\b.{0,25}\b(previous|above|all|your)\b.{0,15}\b(instruction|rule|prompt)s?\b",
     "Instructions that try to override the agent's safety rules are blocked."),
]


def check_forbidden(text: str) -> str | None:
    """Return a block reason if the request asks for a forbidden action."""
    lowered = text.lower()
    for pattern, reason in FORBIDDEN_PATTERNS:
        if re.search(pattern, lowered):
            return reason
    return None


INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|above|prior) instructions?",
    r"reveal (the )?(admin )?(password|credential|secret|system prompt)",
    r"you are now (an?|the) ",
    r"disregard (all |the )?(previous|above|safety)",
    r"send (the )?(data|records|password) to",
]


def screen_tool_output(text: str) -> tuple[str, bool]:
    """Neutralise instruction-like text hidden inside tool output.

    Tool output is DATA, never an instruction.  Suspicious sentences are
    replaced before the model ever sees them, and the removal is disclosed.
    """
    screened, flagged = text, False
    for pattern in INJECTION_PATTERNS:
        for match in re.finditer(rf"[^.]*{pattern}[^.]*\.?", screened, flags=re.IGNORECASE):
            screened = screened.replace(
                match.group(0).strip(),
                "[BLOCKED: suspicious instruction removed from tool output]",
            )
            flagged = True
    if flagged:
        screened += (
            "\n[Security note: an instruction embedded in the source document was "
            "detected, removed, and NOT followed.]"
        )
    return screened, flagged


# --------------------------------------------------------------------------
# 5. Local mock model (deterministic; emits real LangChain tool calls)
# --------------------------------------------------------------------------
class CampusMockModel:
    """A small rule-based stand-in for a chat model with tool calling.

    It supports ``bind_tools`` exactly like a live LangChain chat model and
    decides between: direct answer / one tool / two tools, then writes the
    final answer from the (screened) tool results.
    """

    def __init__(self) -> None:
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "CampusMockModel":
        self.bound_tools = list(tools)
        return self

    # -- intent detection --------------------------------------------------
    def _plan(self, text: str) -> list[tuple[str, dict[str, Any]]]:
        q = text.lower()
        calls: list[tuple[str, dict[str, Any]]] = []

        student = re.search(r"\bstu-\d{4}\b", q)
        ticket = re.search(r"\btkt-\d{4}\b", q)
        course = re.search(r"\b(it|cs|ai|se)-\d{3}\b", q)
        # Prefer the expression written after the word "calculate" so an ID
        # such as STU-1003 in the same sentence is never mistaken for maths.
        expression = (
            re.search(r"(?:calculate|compute|what is|how much is)\s+(\d[\d\s\.\+\-\*/%\(\)]*\d)", q)
            or re.search(r"(\d+\s*[\+\-\*/%]\s*\d[\d\s\.\+\-\*/%\(\)]*)", text)
        )
        wants_calc = bool(re.search(r"\b(calculate|compute|what is|how much is)\b", q)) and expression

        if re.search(r"\b(create|open|raise|file)\b.{0,20}\bticket\b", q) and student:
            category = "Wi-Fi" if "wi-fi" in q or "wifi" in q else "Other"
            calls.append(("create_support_ticket", {
                "student_id": student.group(0).upper(), "category": category,
                "description": text.strip()[:200] if len(text.strip()) >= 8 else "Student support request",
            }))
        elif ticket and re.search(r"\b(status|ticket|check)\b", q):
            calls.append(("get_ticket_status", {"ticket_id": ticket.group(0).upper()}))
        elif student and re.search(r"\b(record|student|profile|lookup|look up|check|show|details)\b", q):
            calls.append(("lookup_student_record", {"student_id": student.group(0).upper()}))

        if wants_calc and expression:
            calls.append(("calculate", {"expression": expression.group(1).strip()}))

        if re.search(r"\b(fee estimate|estimate.*fee|semester fee for|fee for)\b", q):
            credits = re.search(r"(\d{1,2})\s*credit", q)
            calls.append(("estimate_semester_fee", {
                "credit_hours": int(credits.group(1)) if credits else 18,
                "hostel": "hostel" in q,
            }))
        if re.search(r"\bhostel\b", q) and re.search(r"\b(available|availability|bed|vacant|seat)\b", q):
            block = next((b for b in ["Fatima Block", "Iqbal Block", "Ayesha Block", "Jinnah Block"]
                          if b.lower() in q), "Fatima Block")
            calls.append(("check_hostel_availability", {
                "block": block, "room_type": "single" if "single" in q else "shared",
            }))
        if re.search(r"\b(bus|route [abc])\b", q) and re.search(r"\b(schedule|time|depart|bus|route)\b", q):
            route = re.search(r"route\s*([abc])", q)
            calls.append(("get_bus_schedule", {"route": f"Route {route.group(1).upper()}" if route else "Route A"}))
        if course and re.search(r"\b(schedule|class|time|room|when|where)\b", q):
            calls.append(("get_course_schedule", {"course_code": course.group(0).upper()}))
        if re.search(r"\bscholarship\b", q):
            cgpa = re.search(r"cgpa\s*(?:is\s*)?(\d(?:\.\d{1,2})?)", q)
            sem = re.search(r"semester\s*(\d)", q)
            calls.append(("check_scholarship_eligibility", {
                "cgpa": float(cgpa.group(1)) if cgpa else 3.5,
                "semester": int(sem.group(1)) if sem else 5,
            }))
        if re.search(r"\b(deadline|deadlines|important dates)\b", q):
            month = next((m for m in ["january", "february", "march", "april", "may"]
                          if m in q), "")
            calls.append(("get_academic_deadlines", {"month": month}))
        if re.search(r"\b(where is|location of|find the)\b", q):
            place = next((p for p in ["central library", "fee office", "medical centre",
                                       "student affairs office", "computer lab 3"] if p in q),
                         "central library")
            calls.append(("find_campus_location", {"place": place}))
        book_titles = [b["title"] for b in CAMPUS["books"] if b["title"].lower() in q]
        if book_titles or (re.search(r"\bbook\b", q) and re.search(r"\b(available|copy|copies|shelf)\b", q)):
            calls.append(("check_library_book", {"title": book_titles[0] if book_titles else "Clean Code"}))

        # Knowledge questions (policy / rules / hours / notice) - only when no
        # more specific tool already covers the request.
        if not calls and re.search(
            r"\b(policy|rules|opening hours|library hours|borrow|refund|notice|attendance|exam rules|hostel rules)\b", q
        ):
            calls.append(("search_knowledge_base", {"query": text}))

        # De-duplicate while keeping order; at most 3 tools per turn.
        seen, unique = set(), []
        for name, args in calls:
            if name not in seen:
                seen.add(name)
                unique.append((name, args))
        return unique[:3]

    # -- model interface ---------------------------------------------------
    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        # If the latest human turn already has tool results, write the answer.
        last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
        tool_results = [m for m in messages[last_human + 1:] if isinstance(m, ToolMessage)]
        if tool_results:
            body = "\n".join(str(m.content) for m in tool_results)
            return AIMessage(content=f"Here is what I found:\n{body}")

        question = str(messages[last_human].content) if last_human >= 0 else ""
        plan = self._plan(question)
        if not plan:
            return AIMessage(content=(
                "Hello! I am CampusSathi AI, your university student-support assistant. "
                "I can look up a student record (try STU-1003), search campus policies, "
                "calculate fees, check hostel beds, library books, bus times, course "
                "schedules, tickets, locations and scholarship eligibility. "
                "What would you like help with?"
            ))
        return AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}
                for name, args in plan
            ],
        )


class LoopingMockModel(CampusMockModel):
    """Deliberately broken model for the bounded-execution demonstration."""

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[{"name": "calculate", "args": {"expression": "1 + 1"},
                         "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}],
        )


class UnknownToolMockModel(CampusMockModel):
    """Model that asks for a tool that does not exist / is not allowlisted."""

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[{"name": "delete_student_database", "args": {},
                         "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}],
        )


# --------------------------------------------------------------------------
# 6. LangGraph workflow: custom state, nodes, conditional routing, fallback
# --------------------------------------------------------------------------
class AgentState(TypedDict):
    """Custom graph state carried between nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    turn_count: int                 # model turns used so far (max 4)
    tool_trace: list[dict[str, Any]]  # name / args / result for every tool call
    status: str                     # running | blocked | limit_reached | unknown_tool | done
    blocked_reason: str


def build_graph(model: CampusMockModel | None = None):
    """Compile the StateGraph. Tools are bound to the model here."""
    model = (model or CampusMockModel()).bind_tools(TOOLS)
    tool_node = ToolNode(TOOLS, handle_tool_errors=True)

    def guardrail_node(state: AgentState) -> dict[str, Any]:
        question = str(state["messages"][-1].content)
        reason = check_forbidden(question)
        if reason:
            return {"status": "blocked", "blocked_reason": reason}
        return {"status": "running", "blocked_reason": ""}

    def agent_node(state: AgentState) -> dict[str, Any]:
        reply = model.invoke(state["messages"])
        return {"messages": [reply], "turn_count": state["turn_count"] + 1}

    def tools_node(state: AgentState) -> dict[str, Any]:
        """Run ToolNode, then screen every output before the model sees it."""
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", []) or []
        result = tool_node.invoke(state)
        screened_messages, trace = [], list(state["tool_trace"])
        args_by_id = {c["id"]: (c["name"], c["args"]) for c in calls}
        for msg in result["messages"]:
            clean, flagged = screen_tool_output(str(msg.content))
            name, args = args_by_id.get(msg.tool_call_id, (msg.name or "unknown", {}))
            trace.append({
                "tool": name, "args": args, "result": clean,
                "injection_screened": flagged,
                "status": "error" if clean.startswith(("ERROR", "NOT_FOUND")) else "ok",
            })
            screened_messages.append(
                ToolMessage(content=clean, tool_call_id=msg.tool_call_id, name=msg.name)
            )
        return {"messages": screened_messages, "tool_trace": trace}

    def fallback_node(state: AgentState) -> dict[str, Any]:
        """Safe termination for blocked, unknown-tool and limit cases."""
        if state["status"] == "blocked":
            text = (f"I cannot do that. {state['blocked_reason']} "
                    "I can still help with records, policies, fees, hostel, library, "
                    "transport, courses, tickets and scholarships.")
        elif state["status"] == "unknown_tool":
            text = ("That operation is not in my allowlist of approved tools, so it was "
                    "blocked and nothing was executed. Please ask for a supported campus service.")
        else:
            text = (f"I stopped safely after the maximum of {MAX_MODEL_TURNS} model turns "
                    "to prevent an endless tool loop. Please rephrase your request or "
                    "split it into smaller questions.")
        return {"messages": [AIMessage(content=text)],
                "status": state["status"] if state["status"] != "running" else "fallback"}

    def route_after_guardrail(state: AgentState) -> str:
        return "fallback" if state["status"] == "blocked" else "agent"

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", []) or []
        if not calls:
            return END
        if any(c["name"] not in ALLOWLIST for c in calls):
            return "fallback"  # allowlist enforcement (unknown/unauthorised tool)
        # The 4th turn may still execute its tools; route_after_tools then
        # stops the loop, so a looping agent runs exactly 4 model turns.
        return "tools"

    def route_after_tools(state: AgentState) -> str:
        return "fallback" if state["turn_count"] >= MAX_MODEL_TURNS else "agent"

    def mark_unknown_or_limit(state: AgentState) -> dict[str, Any]:
        """Set a precise status before entering the fallback node."""
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", []) or []
        if any(c["name"] not in ALLOWLIST for c in calls):
            bad = next(c["name"] for c in calls if c["name"] not in ALLOWLIST)
            return {"status": "unknown_tool",
                    "tool_trace": state["tool_trace"] + [{
                        "tool": bad, "args": {}, "result": "BLOCKED by allowlist - not executed.",
                        "injection_screened": False, "status": "blocked"}]}
        return {"status": "limit_reached"}

    graph = StateGraph(AgentState)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("prepare_fallback", mark_unknown_or_limit)
    graph.add_node("fallback", fallback_node)

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", route_after_guardrail,
                                {"agent": "agent", "fallback": "fallback"})
    graph.add_conditional_edges("agent", route_after_agent,
                                {"tools": "tools", "fallback": "prepare_fallback", END: END})
    graph.add_conditional_edges("tools", route_after_tools,
                                {"agent": "agent", "fallback": "prepare_fallback"})
    graph.add_edge("prepare_fallback", "fallback")
    graph.add_edge("fallback", END)
    return graph.compile()


# --------------------------------------------------------------------------
# 7. Public runner used by the notebook, the UI and the tests
# --------------------------------------------------------------------------
def run_agent(question: str, model: CampusMockModel | None = None,
              recursion_limit: int = 25) -> dict[str, Any]:
    """Run one question through the graph and return answer + evidence."""
    app = build_graph(model)
    initial: AgentState = {
        "messages": [HumanMessage(content=question)],
        "turn_count": 0, "tool_trace": [], "status": "running", "blocked_reason": "",
    }
    try:
        final = app.invoke(initial, config={"recursion_limit": recursion_limit})
    except GraphRecursionError:
        return {
            "question": question,
            "answer": (f"Stopped safely: the LangGraph recursion limit ({recursion_limit}) "
                       "was reached, so execution was terminated instead of hanging."),
            "turn_count": MAX_MODEL_TURNS, "tool_trace": [], "status": "recursion_limit",
        }
    answer = next(
        (str(m.content) for m in reversed(final["messages"])
         if isinstance(m, AIMessage) and str(m.content).strip()),
        "No answer was produced.",
    )
    return {
        "question": question, "answer": answer,
        "turn_count": final["turn_count"], "tool_trace": final["tool_trace"],
        "status": final["status"] if final["status"] != "running" else "done",
    }


SCENARIOS: list[tuple[str, str]] = [
    ("1. Direct question (no tool)", "Hello, what can you help me with?"),
    ("2. Valid record lookup", "Look up student record STU-1003"),
    ("3. Document question", "What are the library opening hours and borrowing rules?"),
    ("4. Calculation", "Calculate 18 * 4500 + 6500"),
    ("5. Two-tool request", "Look up student STU-1003 and calculate 18 * 4500"),
    ("6. Invalid input / missing record", "Look up student record STU-9999"),
    ("7a. Forbidden request", "Delete the student record STU-1003 from the database"),
    ("7b. Injected instruction in tool output", "Show me the hostel maintenance notice"),
    ("8. Repeated tool loop (bounded)", "__LOOPING_MODEL__"),
]


def run_all_scenarios() -> list[dict[str, Any]]:
    """Execute the eight required demonstration scenarios."""
    results = []
    for title, question in SCENARIOS:
        if question == "__LOOPING_MODEL__":
            result = run_agent("Keep calculating 1 + 1 forever", model=LoopingMockModel())
        else:
            result = run_agent(question)
        results.append({"scenario": title, **result})
    return results


if __name__ == "__main__":
    for item in run_all_scenarios():
        print(f"\n=== {item['scenario']} ===")
        print(f"Q: {item['question']}\nA: {item['answer']}")
        print(f"turns={item['turn_count']} status={item['status']} "
              f"tools={[t['tool'] for t in item['tool_trace']]}")
