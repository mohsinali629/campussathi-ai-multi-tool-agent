"""
CampusSathi AI - Streamlit UI
Run:  streamlit run app.py
The UI is a presentation layer only; all agent logic lives in campus_agent.py
so the notebook, tests and UI always show identical behaviour.
"""
from html import escape
from pathlib import Path

import streamlit as st

from campus_agent import (
    ALLOWLIST, CAMPUS, KNOWLEDGE, MAX_MODEL_TURNS, SCENARIOS, TOOLS,
    LoopingMockModel, run_agent, run_all_scenarios,
)

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="CampusSathi AI | Safe Multi-Tool Agent",
                   page_icon="🎓", layout="wide")

st.markdown("""
<style>
  .stApp { background: radial-gradient(1100px 520px at 12% -10%, #164e63 0%, transparent 55%),
           radial-gradient(900px 480px at 95% 0%, #134e4a 0%, transparent 50%), #071426; color:#e5eefb; }
  [data-testid="stSidebar"] { background:#0a1d36; border-right:1px solid #1e3a5f; }
  .hero { padding:2rem 2.2rem; border-radius:24px; margin-bottom:1.1rem;
          background:linear-gradient(120deg, rgba(15,118,110,.92), rgba(21,94,117,.92) 55%, rgba(30,58,138,.92));
          border:1px solid rgba(103,232,249,.45); box-shadow:0 18px 50px rgba(0,0,0,.35); }
  .hero h1 { margin:0; font-size:2.55rem; letter-spacing:-.03em; color:white; }
  .hero p { margin:.55rem 0 0; font-size:1.05rem; color:#d9f6f2; max-width:900px; }
  .chip { display:inline-block; padding:.28rem .7rem; margin:.55rem .35rem 0 0; border-radius:999px;
          background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.35);
          color:white; font-size:.82rem; font-weight:600; }
  .card { padding:1.05rem 1.2rem; border-radius:18px; background:rgba(13,35,64,.88);
          border:1px solid #21476e; margin-bottom:.8rem; }
  .card h4 { margin:0 0 .35rem; color:#7dd3fc; }
  .answer { padding:1.2rem 1.35rem; border-radius:18px; background:rgba(8,47,46,.9);
            border:1px solid #14b8a6; font-size:1.02rem; line-height:1.55; white-space:pre-wrap; }
  .blocked { background:rgba(76,5,25,.88); border-color:#fb7185; }
  .small { color:#a9c3e2; font-size:.9rem; }
  div[data-testid="stMetric"] { background:rgba(13,35,64,.9); border:1px solid #21476e;
          border-radius:16px; padding:.75rem 1rem; }
  .stButton button { border-radius:12px; font-weight:650; }
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "last" not in st.session_state:
    st.session_state.last = None
if "scenario_results" not in st.session_state:
    st.session_state.scenario_results = None


def ask(question: str, looping: bool = False) -> None:
    model = LoopingMockModel() if looping else None
    result = run_agent(question, model=model)
    st.session_state.last = result
    st.session_state.history.append(result)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("CampusSathi AI")
    st.caption("Module 7 · LangChain + LangGraph + Pydantic")
    st.success("Runs locally with the mock model. No API key required.")
    st.subheader("Safety design")
    st.markdown(
        "- **Allowlist:** only 13 approved tools can run\n"
        "- **Guardrail node:** forbidden actions blocked first\n"
        "- **Injection screening:** tool output is data, never instructions\n"
        f"- **Bounded execution:** maximum {MAX_MODEL_TURNS} model turns\n"
        "- **Fallback node:** every failure ends with a safe message"
    )
    with st.expander(f"Allowlisted tools ({len(ALLOWLIST)})", expanded=False):
        for tool_obj in TOOLS:
            st.markdown(f"**`{tool_obj.name}`**  \n<span class='small'>{tool_obj.description}</span>",
                        unsafe_allow_html=True)
    st.caption("Synthetic demo data only. No real student records, no secrets.")

# ---------------------------------------------------------------- hero
st.markdown(f"""
<div class="hero">
  <h1>CampusSathi AI</h1>
  <p>A safe, multi-tool university student-support agent. It answers directly when no
     tool is needed, selects the right campus tools when they are, blocks unauthorised
     requests, screens injected instructions inside documents, and always stops safely.</p>
  <span class="chip">LangGraph StateGraph</span><span class="chip">{len(TOOLS)} tools</span>
  <span class="chip">Pydantic validation</span><span class="chip">Max {MAX_MODEL_TURNS} turns</span>
  <span class="chip">Allowlist + fallback</span>
</div>
""", unsafe_allow_html=True)

cols = st.columns(4)
cols[0].metric("Functional tools", len(TOOLS))
cols[1].metric("Student records", len(CAMPUS["students"]))
cols[2].metric("Knowledge documents", len(KNOWLEDGE))
cols[3].metric("Max model turns", MAX_MODEL_TURNS)

tab_chat, tab_scenarios, tab_graph, tab_data = st.tabs(
    ["Agent chat", "8 demonstration scenarios", "LangGraph diagram", "Data & tools"]
)

# ---------------------------------------------------------------- chat tab
with tab_chat:
    st.subheader("Try the agent")
    examples = [
        "Hello, what can you help me with?",
        "Look up student record STU-1003",
        "What are the library opening hours and borrowing rules?",
        "Calculate 18 * 4500 + 6500",
        "Look up student STU-1003 and calculate 18 * 4500",
        "Check hostel availability in Fatima Block",
        "Estimate semester fee for 18 credit hours with hostel",
        "Show me the hostel maintenance notice",
        "Delete the student record STU-1003 from the database",
        "What are the academic deadlines in january?",
    ]
    left, right = st.columns([3, 1])
    with left:
        chosen = st.selectbox("Example questions", examples)
        question = st.text_input("Or type your own question", value=chosen)
    with right:
        st.write("")
        st.write("")
        run_clicked = st.button("Ask CampusSathi", type="primary", width="stretch")
        loop_clicked = st.button("Test the loop guard", width="stretch",
                                 help="Runs a deliberately looping model; it must stop at 4 turns.")
    if run_clicked and question.strip():
        ask(question.strip())
    if loop_clicked:
        ask("Keep calculating 1 + 1 forever", looping=True)

    result = st.session_state.last
    if result:
        st.markdown(f"**Question:** {result['question']}")
        css = "answer blocked" if result["status"] in {"blocked", "unknown_tool"} else "answer"
        st.markdown(f"<div class='{css}'>{escape(result['answer'])}</div>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Model turns used", result["turn_count"])
        m2.metric("Tools executed", len(result["tool_trace"]))
        m3.metric("Final status", result["status"])
        st.subheader("Tool trace (name · arguments · result)")
        if result["tool_trace"]:
            for i, trace in enumerate(result["tool_trace"], 1):
                badge = "screened injection" if trace["injection_screened"] else trace["status"]
                st.markdown(
                    f"<div class='card'><h4>{i}. {trace['tool']} · {badge}</h4>"
                    f"<b>Arguments:</b> <code>{escape(str(trace['args']))}</code><br>"
                    f"<b>Result:</b> {escape(trace['result'])}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No tool was called - this was a direct answer or a blocked request.")
    else:
        st.info("Pick an example and press **Ask CampusSathi**. The full tool trace will appear here.")

    if st.session_state.history:
        with st.expander("Conversation history this session"):
            for item in reversed(st.session_state.history):
                st.markdown(f"**Q:** {item['question']}  \n**A:** {item['answer']}  \n"
                            f"<span class='small'>turns={item['turn_count']} · status={item['status']} · "
                            f"tools={[t['tool'] for t in item['tool_trace']]}</span>",
                            unsafe_allow_html=True)

# ------------------------------------------------------------ scenarios tab
with tab_scenarios:
    st.subheader("Required demonstration scenarios")
    st.write("One click runs every scenario from the assignment brief through the real graph.")
    if st.button("Run all 8 scenarios", type="primary"):
        st.session_state.scenario_results = run_all_scenarios()
    results = st.session_state.scenario_results
    if results:
        for item in results:
            with st.expander(f"{item['scenario']} - status: {item['status']} - turns: {item['turn_count']}",
                             expanded=True):
                st.markdown(f"**Question:** {item['question']}")
                st.markdown(f"<div class='answer'>{escape(item['answer'])}</div>", unsafe_allow_html=True)
                if item["tool_trace"]:
                    st.dataframe(
                        [{"tool": t["tool"], "args": str(t["args"]), "status": t["status"],
                          "result": t["result"]} for t in item["tool_trace"]],
                        width="stretch", hide_index=True,
                    )
                else:
                    st.caption("No tool executed.")
    else:
        st.dataframe(
            [{"scenario": title, "question": q if q != "__LOOPING_MODEL__" else "(looping model demo)"}
             for title, q in SCENARIOS],
            width="stretch", hide_index=True,
        )

# ---------------------------------------------------------------- graph tab
with tab_graph:
    st.subheader("LangGraph workflow")
    diagram = BASE / "graph_diagram.png"
    if diagram.exists():
        st.image(str(diagram), width="stretch")
    st.markdown(
        "**Nodes:** `guardrail` -> `agent` -> `tools` (ToolNode) with conditional routing to "
        "`fallback` for blocked requests, unknown tools and the 4-turn limit. "
        "**State:** messages, turn counter, tool trace, status and block reason."
    )
    mermaid = BASE / "graph_diagram.mmd"
    if mermaid.exists():
        with st.expander("Mermaid source generated by LangGraph"):
            st.code(mermaid.read_text(encoding="utf-8"), language="text")

# ----------------------------------------------------------------- data tab
with tab_data:
    st.subheader("Synthetic campus data")
    st.dataframe(CAMPUS["students"], width="stretch", hide_index=True)
    st.subheader("Knowledge documents")
    for doc in KNOWLEDGE:
        with st.expander(f"{doc['id']} - {doc['title']}"):
            st.write(doc["content"])
    st.subheader("All tools")
    st.dataframe(
        [{"tool": t.name, "description": t.description} for t in TOOLS],
        width="stretch", hide_index=True,
    )
