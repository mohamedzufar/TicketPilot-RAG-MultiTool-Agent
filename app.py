import html
import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent import run_ticket_agent
from rag.retriever import cache_status, search_policy_docs
from tools import ORDERS, lookup_order_status

load_dotenv()

st.set_page_config(
    page_title="TicketPilot",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODERN_APPLE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg: #f5f5f7;
    --surface: #ffffff;
    --surface-2: #f8f8fa;
    --ink: #1d1d1f;
    --ink-2: #6e6e73;
    --ink-3: #86868b;
    --accent: #0071e3;
    --accent-hover: #0077ed;
    --green: #248a3d;
    --orange: #b25000;
    --red: #c91810;
    --border: rgba(0, 0, 0, 0.07);
    --control-border: rgba(0, 0, 0, 0.12);
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.04), 0 6px 20px rgba(0, 0, 0, 0.025);
}

html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", system-ui, sans-serif;
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background: radial-gradient(1200px 500px at 80% -10%, rgba(0, 113, 227, 0.045), transparent 60%), var(--bg);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: rgba(245, 245, 247, 0.72);
    backdrop-filter: saturate(180%) blur(18px);
}

#MainMenu, footer {
    visibility: hidden;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1120px;
    padding-top: 1.85rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(251, 251, 253, 0.88);
    backdrop-filter: saturate(180%) blur(24px);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: var(--ink);
}

[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    display: none;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 4px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
    background: transparent;
    border-radius: 10px;
    padding: 0.48rem 0.78rem;
    margin: 0;
    border: 1px solid transparent;
    transition: background-color 0.15s ease, box-shadow 0.15s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: rgba(0, 0, 0, 0.035);
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: var(--surface);
    border-color: var(--border);
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {
    color: var(--accent) !important;
    font-weight: 600;
}

.brand-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.2rem 0.2rem 1rem;
}

.brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: linear-gradient(145deg, #1d1d1f, #3a3a3c);
    color: #ffffff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.14);
}

.brand-name {
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: -0.022em;
    color: var(--ink);
}

.sidebar-card {
    margin-top: 1.2rem;
    padding: 0.8rem 0.9rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
    font-size: 0.78rem;
    color: var(--ink-2);
}

.sidebar-card-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 3px 0;
}

.status-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-right: 6px;
}

/* Header */
.page-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    margin-bottom: 1.35rem;
}

.page-head h1 {
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.12;
    color: var(--ink);
    margin: 0 0 0.25rem;
}

.page-head p {
    font-size: 0.94rem;
    color: var(--ink-2);
    margin: 0;
}

/* Cards & Metrics */
.surface-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    box-shadow: var(--shadow-sm);
    margin-bottom: 0.95rem;
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 1rem;
}

.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    box-shadow: var(--shadow-sm);
}

.metric-label {
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--ink-2);
}

.metric-val {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    margin-top: 3px;
}

.ticket-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding-bottom: 0.85rem;
    margin-bottom: 0.85rem;
    border-bottom: 1px solid var(--border);
}

.avatar-circle {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: rgba(0, 113, 227, 0.1);
    color: var(--accent);
    font-weight: 600;
    font-size: 0.86rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.reply-panel {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    font-size: 0.94rem;
    line-height: 1.6;
    color: var(--ink);
    white-space: pre-wrap;
    margin: 0.75rem 0;
}

.field-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 0.9rem;
}

.field-tile {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.78rem 0.95rem;
}

.field-label {
    font-size: 0.74rem;
    color: var(--ink-2);
    margin-bottom: 3px;
}

.field-val {
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--ink);
}

.pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.22rem 0.62rem;
    border-radius: 980px;
    background: #f2f2f7;
    color: var(--ink);
}

.pill-blue { background: rgba(0, 113, 227, 0.1); color: var(--accent); }
.pill-green { background: rgba(52, 199, 89, 0.14); color: var(--green); }
.pill-orange { background: rgba(255, 149, 0, 0.14); color: var(--orange); }
.pill-red { background: rgba(255, 59, 48, 0.12); color: var(--red); }

.mono-chip {
    font-family: "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 0.75rem;
    background: #f2f2f7;
    border: 1px solid rgba(0, 0, 0, 0.05);
    padding: 0.18rem 0.5rem;
    border-radius: 7px;
    color: var(--ink);
}

.score-bar-track {
    width: 84px;
    height: 5px;
    border-radius: 980px;
    background: #e5e5ea;
    overflow: hidden;
    display: inline-block;
    vertical-align: middle;
    margin-left: 8px;
}

.score-bar-fill {
    height: 100%;
    border-radius: 980px;
    background: var(--accent);
}

/* Controls */
.stButton > button,
.stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 500 !important;
    font-size: 0.87rem !important;
    padding: 0.45rem 0.95rem !important;
    border: 1px solid var(--control-border) !important;
    background: var(--surface) !important;
    color: var(--ink) !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
    transition: all 0.15s ease !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #fafafa !important;
    border-color: rgba(0, 0, 0, 0.22) !important;
}

.stButton > button[kind="primary"] {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #ffffff !important;
    box-shadow: 0 2px 8px rgba(0, 113, 227, 0.22) !important;
}

.stButton > button[kind="primary"]:hover {
    background: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
}

[data-baseweb="input"] > div,
[data-baseweb="select"] > div {
    border-radius: 10px !important;
    border-color: var(--control-border) !important;
    background: var(--surface) !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.025) !important;
}

[data-testid="stTabs"] [role="tablist"] {
    gap: 4px;
    background: #ececf0;
    padding: 3px;
    border-radius: 10px;
    width: fit-content;
    border-bottom: none !important;
}

[data-testid="stTabs"] button[role="tab"] {
    border-radius: 8px !important;
    padding: 0.32rem 0.85rem !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    color: var(--ink-2) !important;
    border: none !important;
}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: var(--surface) !important;
    color: var(--ink) !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
}

[data-testid="stTabHighlight"] {
    display: none !important;
}

[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.025) !important;
}

[data-testid="stDataFrame"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.3rem;
    box-shadow: var(--shadow-sm);
}
</style>
"""

st.markdown(MODERN_APPLE_CSS, unsafe_allow_html=True)


def get_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "").strip()
        except Exception:
            pass
    return key


def get_model() -> str:
    model = os.getenv("GROQ_MODEL", "").strip()
    if not model:
        try:
            model = st.secrets.get("GROQ_MODEL", "openai/gpt-oss-20b")
        except Exception:
            model = "openai/gpt-oss-20b"
    return model


@st.cache_data(show_spinner=False)
def load_tickets():
    return json.loads(Path("tickets.json").read_text(encoding="utf-8"))


def page_head(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-head"><div><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div></div>',
        unsafe_allow_html=True,
    )


def show_result(result: dict) -> None:
    category = str(result.get("category", "other")).lower()
    needs_human = bool(result.get("needs_human"))
    safety_cap = bool(result.get("safety_cap_hit"))
    tools_called = result.get("tools_called", [])
    policy_sources = result.get("policy_sources", [])
    reply_text = html.escape(result.get("reply", ""))
    rounds = int(result.get("tool_rounds", 0))
    model_name = html.escape(str(result.get("model", "—")))

    if safety_cap:
        status_pill = '<span class="pill pill-red"><span class="status-dot" style="background:#c91810;"></span>Safety cap</span>'
    elif needs_human:
        status_pill = '<span class="pill pill-orange"><span class="status-dot" style="background:#b25000;"></span>Human review</span>'
    else:
        status_pill = '<span class="pill pill-green"><span class="status-dot" style="background:#248a3d;"></span>Ready</span>'

    tools_html = (
        " <span style='color:#86868b;'>→</span> ".join(
            f'<span class="mono-chip">{html.escape(t)}</span>' for t in tools_called
        )
        or '<span style="color:#86868b;font-size:0.84rem;">No tools invoked</span>'
    )
    sources_html = (
        " ".join(f'<span class="pill pill-blue">{html.escape(s)}</span>' for s in policy_sources)
        if policy_sources
        else '<span style="color:#86868b;font-size:0.84rem;">No policy sources cited</span>'
    )

    tab_reply, tab_trace = st.tabs(["Draft Reply", "Tool Trace"])

    with tab_reply:
        st.markdown(
            f"""
            <div class="surface-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                    <div style="display:flex;gap:6px;align-items:center;">
                        <span class="pill">{html.escape(category.capitalize())}</span>
                        {status_pill}
                    </div>
                    <div style="font-size:0.78rem;color:#6e6e73;">
                        {rounds} rounds · <span class="mono-chip">{model_name}</span>
                    </div>
                </div>
                <div class="reply-panel">{reply_text}</div>
                <div style="display:flex;flex-direction:column;gap:8px;font-size:0.82rem;color:#6e6e73;">
                    <div>Tools: {tools_html}</div>
                    <div>Sources: {sources_html}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_trace:
        trace = result.get("tool_trace", [])
        if not trace:
            st.caption("No tool calls recorded.")
        for item in trace:
            with st.expander(f"{item['tool']} · {json.dumps(item['arguments'], ensure_ascii=False)}", expanded=True):
                st.json(item["result"])


with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-mark">TP</div>
            <div class="brand-name">TicketPilot</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Workspace",
        ["Overview", "Ticket Triage", "Order Lookup", "Policy Search", "Knowledge Base & Cache"],
    )

    has_key = bool(get_key())
    dot_color = "#248a3d" if has_key else "#b25000"
    key_label = "Connected" if has_key else "Missing"
    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-card-row">
                <span>Groq API</span>
                <span style="font-weight:600;color:#1d1d1f;"><span class="status-dot" style="background:{dot_color};"></span>{key_label}</span>
            </div>
            <div class="sidebar-card-row">
                <span>Model</span>
                <span class="mono-chip">{html.escape(get_model())}</span>
            </div>
            <div class="sidebar-card-row">
                <span>Index</span>
                <span style="font-weight:500;color:#1d1d1f;">Local TF-IDF</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if page == "Overview":
    page_head("Overview", "Support queue and workspace metrics using local demo records.")
    tickets = load_tickets()
    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card"><div class="metric-label">Sample tickets</div><div class="metric-val">{len(tickets)}</div></div>
            <div class="metric-card"><div class="metric-label">Demo orders</div><div class="metric-val">{len(ORDERS)}</div></div>
            <div class="metric-card"><div class="metric-label">Agent tools</div><div class="metric-val">4</div></div>
            <div class="metric-card"><div class="metric-label">Policy docs</div><div class="metric-val">6</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.dataframe(
        [
            {
                "Ticket": t["ticket_id"],
                "Subject": t["subject"],
                "Customer": t.get("customer_email") or "—",
                "Order": t.get("order_id") or "—",
            }
            for t in tickets
        ],
        width="stretch",
        hide_index=True,
    )

elif page == "Ticket Triage":
    page_head("Ticket Triage", "Inspect a ticket, run tool-assisted classification, and review the drafted reply.")
    tickets = load_tickets()
    selected = st.selectbox(
        "Ticket",
        tickets,
        format_func=lambda t: f"{t['ticket_id']} · {t['subject']}",
    )

    order_label = selected.get("order_id") or "None"
    customer_label = selected.get("customer_email") or "—"
    initial = html.escape((customer_label[:1] or "?").upper())
    st.markdown(
        f"""
        <div class="surface-card">
            <div class="ticket-header">
                <div style="display:flex;align-items:center;gap:10px;">
                    <span class="avatar-circle">{initial}</span>
                    <div>
                        <div style="font-weight:600;font-size:1rem;color:#1d1d1f;">{html.escape(selected['subject'])}</div>
                        <div style="font-size:0.8rem;color:#6e6e73;">{html.escape(customer_label)}</div>
                    </div>
                </div>
                <div style="display:flex;align-items:center;gap:6px;">
                    <span class="pill pill-blue">{html.escape(selected['ticket_id'])}</span>
                    <span class="mono-chip">Order: {html.escape(order_label)}</span>
                </div>
            </div>
            <div style="font-size:0.95rem;line-height:1.56;color:#1d1d1f;">{html.escape(selected['body'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    if c1.button("Run triage", type="primary", width="stretch"):
        with st.spinner("Running agent..."):
            try:
                st.session_state["single_result"] = run_ticket_agent(selected)
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")

    if c2.button("Run all tickets", width="stretch"):
        results = []
        progress = st.progress(0)
        for idx, ticket in enumerate(tickets):
            try:
                results.append({"ticket_id": ticket["ticket_id"], "subject": ticket["subject"], **run_ticket_agent(ticket)})
            except Exception as exc:
                results.append(
                    {
                        "ticket_id": ticket["ticket_id"],
                        "subject": ticket["subject"],
                        "category": "error",
                        "reply": str(exc),
                        "tools_called": [],
                        "tool_trace": [],
                    }
                )
            progress.progress((idx + 1) / len(tickets))
        st.session_state["batch_results"] = results

    if st.session_state.get("single_result"):
        show_result(st.session_state["single_result"])

    if st.session_state.get("batch_results"):
        st.subheader("Batch results")
        batch = st.session_state["batch_results"]
        st.dataframe(
            [
                {
                    "Ticket": r["ticket_id"],
                    "Category": r.get("category"),
                    "Tools": ", ".join(r.get("tools_called", [])),
                    "Sources": ", ".join(r.get("policy_sources", [])),
                    "Human review": r.get("needs_human", False),
                }
                for r in batch
            ],
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download JSON",
            json.dumps(batch, indent=2, ensure_ascii=False),
            "ticketpilot_batch_results.json",
            "application/json",
        )

elif page == "Order Lookup":
    page_head("Order Lookup", "Verify order status, hub location, and delivery estimate.")
    order_ids = list(ORDERS.keys())
    if "lookup_order_id" not in st.session_state:
        st.session_state["lookup_order_id"] = order_ids[0]

    col_in, col_btn = st.columns([4, 1], vertical_alignment="bottom")
    order_id = col_in.text_input("Order ID", key="lookup_order_id", placeholder="A123")
    run_lookup = col_btn.button("Look up", type="primary", width="stretch")

    st.caption("Quick select")
    qcols = st.columns(len(order_ids))
    picked_id = None
    for qcol, oid in zip(qcols, order_ids):
        if qcol.button(oid, key=f"pick_{oid}", width="stretch"):
            picked_id = oid

    target_id = picked_id or (order_id if run_lookup else None)
    if target_id:
        result = lookup_order_status(target_id)
        if result["success"]:
            data = result["data"]
            status_text = str(data.get("status", "Unknown"))
            if status_text in {"Delivered", "Shipped"}:
                pill_cls, dot = "pill-green", "#248a3d"
            elif status_text == "Cancelled":
                pill_cls, dot = "pill-red", "#c91810"
            else:
                pill_cls, dot = "pill-blue", "#0071e3"
            delivery = data.get("estimated_delivery") or "—"
            amount = f"₹{data.get('amount', 0):,}"
            st.markdown(
                f"""
                <div class="surface-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <strong style="font-size:1.08rem;">Order {html.escape(str(data.get('order_id')))}</strong>
                        <span class="pill {pill_cls}"><span class="status-dot" style="background:{dot};"></span>{html.escape(status_text)}</span>
                    </div>
                    <div class="field-grid">
                        <div class="field-tile"><div class="field-label">Location</div><div class="field-val">{html.escape(str(data.get('location', '—')))}</div></div>
                        <div class="field-tile"><div class="field-label">Estimated delivery</div><div class="field-val">{html.escape(str(delivery))}</div></div>
                        <div class="field-tile"><div class="field-label">Amount</div><div class="field-val">{html.escape(amount)}</div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning(result["message"])

elif page == "Policy Search":
    page_head("Policy Search", "Search local policy documents using TF-IDF cosine similarity.")
    presets = [
        "Refund window for damaged items",
        "Shipping delay investigation",
        "How to request a return",
        "Payment failed bank reversal",
    ]
    if "policy_query" not in st.session_state:
        st.session_state["policy_query"] = ""

    col_q, col_k = st.columns([4, 1], vertical_alignment="bottom")
    query = col_q.text_input("Query", key="policy_query", placeholder="What is the refund window for damaged items?")
    top_k = col_k.slider("Results", 1, 5, 3)

    pcols = st.columns(len(presets))
    picked_query = None
    for idx, (pcol, pq) in enumerate(zip(pcols, presets)):
        if pcol.button(pq, key=f"pq_{idx}", width="stretch"):
            picked_query = pq

    search_clicked = st.button("Search", type="primary")
    active_query = picked_query or (query if search_clicked else "")
    if active_query:
        result = search_policy_docs(active_query, top_k)
        if result.get("results"):
            for item in result["results"]:
                pct = max(4, min(100, int(round(float(item["score"]) * 100))))
                st.markdown(
                    f"""
                    <div class="surface-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                            <div style="display:flex;align-items:center;gap:6px;">
                                <span class="pill pill-blue">{html.escape(item['source'])}</span>
                                <span class="mono-chip">{html.escape(item['chunk_id'])}</span>
                            </div>
                            <div style="font-size:0.78rem;color:#6e6e73;">
                                Score {item['score']}
                                <span class="score-bar-track"><span class="score-bar-fill" style="width:{pct}%;"></span></span>
                            </div>
                        </div>
                        <div style="font-size:0.93rem;line-height:1.55;color:#1d1d1f;">{html.escape(item['text'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.warning("No relevant policy chunk found.")

elif page == "Knowledge Base & Cache":
    page_head("Knowledge Base & Cache", "Indexed policy documents and SHA-256 cached TF-IDF vectors.")
    status = cache_status()
    doc_count = len(list(Path("knowledge_base").glob("*.txt")))
    total_chunks = max(1, status["document_chunks"])
    coverage = int(round((status["cached_chunks"] / total_chunks) * 100))

    st.markdown(
        f"""
        <div class="metric-grid" style="grid-template-columns:repeat(3,1fr);">
            <div class="metric-card"><div class="metric-label">Documents</div><div class="metric-val">{doc_count}</div></div>
            <div class="metric-card"><div class="metric-label">Document chunks</div><div class="metric-val">{status['document_chunks']}</div></div>
            <div class="metric-card"><div class="metric-label">Cached chunks</div><div class="metric-val">{status['cached_chunks']} <span style="font-size:0.85rem;font-weight:500;color:#6e6e73;">({coverage}%)</span></div></div>
        </div>
        <div style="font-size:0.82rem;color:#6e6e73;margin-bottom:1rem;">
            Cache file: <span class="mono-chip">{html.escape(status['cache_file'])}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for p in sorted(Path("knowledge_base").glob("*.txt")):
        with st.expander(p.name):
            st.write(p.read_text(encoding="utf-8"))
