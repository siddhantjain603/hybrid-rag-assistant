"""Look and feel shared with P1 (semantic-cache-assistant): lime = free/cached, amber = LLM call.

Every value placed into HTML is escaped.
"""

from html import escape

import streamlit as st

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=DM+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{
  --bg:#0B0D12; --panel:#11141B; --panel-2:#161A23; --line:#222733; --line-2:#2E3545;
  --ink:#E7EAF0; --dim:#8B93A7; --faint:#566074;
  --hit:#C6F135; --hit-soft:rgba(198,241,53,.12);
  --miss:#FFB020; --miss-soft:rgba(255,176,32,.12);
  --info:#6EA8FF;
  --head:'Bricolage Grotesque','DM Sans',sans-serif;
  --body:'DM Sans',system-ui,sans-serif;
  --mono:'IBM Plex Mono',ui-monospace,monospace;
}
/* ---------- base ---------- */
.stApp{background:var(--bg);}
.stApp, .stMarkdown, p, li, label, input, textarea, button{font-family:var(--body);-webkit-font-smoothing:antialiased;}
.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
  background:radial-gradient(900px 420px at 85% -10%,rgba(198,241,53,.07),transparent 60%),
             radial-gradient(700px 400px at -10% 10%,rgba(110,168,255,.06),transparent 60%);}
.block-container{max-width:1120px;padding-top:1.6rem;padding-bottom:4rem;position:relative;z-index:1;}
header[data-testid="stHeader"]{background:transparent;}
h1,h2,h3{font-family:var(--head)!important;letter-spacing:-.025em;color:var(--ink);}
code,.mono{font-family:var(--mono)!important;}
code{background:var(--panel-2)!important;border:1px solid var(--line);color:var(--hit)!important;border-radius:6px;padding:1px 6px!important;font-size:.88em!important;}
hr{border-color:var(--line)!important;}

/* ---------- top bar ---------- */
.topbar{display:flex;align-items:center;justify-content:space-between;margin-bottom:34px;}
.wordmark{font-family:var(--head);font-weight:800;font-size:19px;letter-spacing:-.03em;color:var(--ink);}
.wordmark b{color:var(--hit);}
.chip{display:inline-flex;align-items:center;gap:8px;font-family:var(--mono);font-size:12px;color:var(--dim);
  border:1px solid var(--line);background:var(--panel);padding:6px 12px;border-radius:999px;}
.chip i{width:7px;height:7px;border-radius:50%;background:var(--hit);box-shadow:0 0 10px var(--hit);}

/* ---------- hero ---------- */
.hero2{padding:8px 0 30px 0;}
.eyebrow{font-family:var(--mono);font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--hit);margin-bottom:16px;}
.hero2 h1{font-weight:800!important;font-size:clamp(38px,6.4vw,68px)!important;line-height:1.0!important;margin:0 0 18px 0!important;padding:0!important;max-width:820px;}
.hero2 h1 em{font-style:normal;color:var(--hit);}
.hero2 p{font-size:18px;line-height:1.6;color:var(--dim);max-width:600px;margin:0;}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--line);border:1px solid var(--line);border-radius:16px;overflow:hidden;margin:30px 0 8px 0;}
.stat{background:var(--panel);padding:16px 18px;}
.stat .k{font-family:var(--mono);font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--faint);}
.stat .v{font-family:var(--mono);font-size:22px;font-weight:600;color:var(--ink);margin-top:6px;}
.stat .v small{font-size:12px;color:var(--dim);font-weight:400;margin-left:4px;}

/* ---------- sections ---------- */
.sec{display:flex;align-items:baseline;gap:12px;margin:38px 0 14px 0;}
.sec .n{font-family:var(--mono);font-size:12px;color:var(--hit);}
.sec h2{font-size:24px!important;margin:0!important;padding:0!important;}
.sec .hint{margin-left:auto;font-size:13px;color:var(--faint);}

/* ---------- how-it-works steps ---------- */
.steps3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;}
.step{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:22px;transition:border-color .2s,transform .2s;}
.step:hover{border-color:var(--hit);transform:translateY(-2px);}
.step .num{font-family:var(--mono);font-size:12px;color:var(--hit);margin-bottom:14px;}
.step h3{font-size:19px!important;margin:0 0 8px 0!important;}
.step p{color:var(--dim);font-size:14.5px;line-height:1.6;margin:0;}
.demo-table{width:100%;border:1px solid var(--line);border-radius:16px;overflow:hidden;background:var(--panel);}
.demo-row{display:flex;align-items:center;gap:14px;padding:14px 18px;border-top:1px solid var(--line);flex-wrap:wrap;}
.demo-row:first-child{border-top:none;}
.demo-row .q{font-family:var(--mono);font-size:14px;color:var(--ink);flex:1;min-width:220px;}
.demo-row .why{font-size:13px;color:var(--dim);}

/* ---------- badges ---------- */
.badge{font-family:var(--mono);font-size:12px;font-weight:600;padding:5px 11px;border-radius:999px;letter-spacing:.04em;white-space:nowrap;}
.badge.hit{color:var(--hit);background:var(--hit-soft);border:1px solid rgba(198,241,53,.35);}
.badge.miss{color:var(--miss);background:var(--miss-soft);border:1px solid rgba(255,176,32,.35);}

/* ---------- inputs ---------- */
.stTextInput label{color:var(--dim)!important;font-size:13px!important;}
.stTextInput>div>div>input{background:var(--panel)!important;border:1px solid var(--line-2)!important;border-radius:14px!important;
  height:52px;font-size:16px;color:var(--ink)!important;padding:0 18px!important;transition:border-color .15s,box-shadow .15s;}
.stTextInput>div>div>input:focus{border-color:var(--hit)!important;box-shadow:0 0 0 4px var(--hit-soft)!important;}
.stTextInput>div>div{background:transparent!important;border:none!important;}
.stButton>button{height:52px;border-radius:14px;font-weight:600;font-size:15px;border:1px solid var(--line-2);
  background:var(--panel);color:var(--ink);transition:transform .12s,border-color .15s,box-shadow .15s;}
.stButton>button:hover{border-color:var(--hit);color:var(--hit);transform:translateY(-1px);}
.stButton>button[kind="primary"]{background:var(--hit);color:#0B0D12;border:none;box-shadow:0 8px 24px rgba(198,241,53,.22);}
.stButton>button[kind="primary"]:hover{color:#0B0D12;box-shadow:0 10px 30px rgba(198,241,53,.38);}
.stButton>button[kind="primary"] p{color:#0B0D12;font-weight:700;}

/* ---------- trace ---------- */
.trace{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:22px;}
.pipe{display:flex;align-items:center;gap:0;margin-bottom:22px;flex-wrap:wrap;row-gap:10px;}
.node{display:flex;align-items:center;gap:9px;font-family:var(--mono);font-size:12.5px;color:var(--ink);
  background:var(--panel-2);border:1px solid var(--line-2);padding:9px 13px;border-radius:10px;}
.node i{width:8px;height:8px;border-radius:50%;background:var(--hit);}
.node.miss i{background:var(--miss);}
.node.skip{color:var(--faint);border-style:dashed;}
.node.skip i{background:var(--faint);}
.link{width:26px;height:1px;background:var(--line-2);}
.gauge{position:relative;height:10px;border-radius:999px;background:var(--panel-2);border:1px solid var(--line);margin:34px 0 10px 0;}
.gauge .zone{position:absolute;left:0;top:0;bottom:0;border-radius:999px 0 0 999px;background:linear-gradient(90deg,rgba(198,241,53,.05),rgba(198,241,53,.28));}
.gauge .pin{position:absolute;top:-7px;width:2px;height:22px;border-radius:2px;}
.gauge .pin span{position:absolute;bottom:26px;left:50%;transform:translateX(-50%);font-family:var(--mono);font-size:11px;white-space:nowrap;}
.gauge .pin.edge-r span{left:auto;right:-4px;transform:none;}
.gauge .pin.edge-l span{left:-4px;transform:none;}
.gauge .pin.below span{bottom:auto;top:26px;}
.gauge .pin.thr{background:var(--ink);}
.gauge .pin.thr span{color:var(--dim);}
.gauge .pin.dist.hit{background:var(--hit);box-shadow:0 0 12px var(--hit);}
.gauge .pin.dist.hit span{color:var(--hit);}
.gauge .pin.dist.miss{background:var(--miss);box-shadow:0 0 12px var(--miss);}
.gauge .pin.dist.miss span{color:var(--miss);}
.gauge-scale{display:flex;justify-content:space-between;font-family:var(--mono);font-size:11px;color:var(--faint);}
.kv{display:flex;gap:28px;flex-wrap:wrap;margin-top:20px;padding-top:18px;border-top:1px solid var(--line);}
.kv div{font-size:12px;color:var(--faint);font-family:var(--mono);text-transform:uppercase;letter-spacing:.08em;}
.kv b{display:block;font-size:20px;color:var(--ink);font-weight:600;margin-top:4px;text-transform:none;letter-spacing:0;}
.answer{margin-top:14px;background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--hit);border-radius:14px;padding:18px 22px;}
.answer.miss{border-left-color:var(--miss);}
.answer .lab{font-family:var(--mono);font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--dim);margin-bottom:8px;}
.answer .txt{color:var(--ink);line-height:1.7;font-size:16px;}
.matched{font-family:var(--mono);font-size:13px;color:var(--dim);margin-top:12px;}
.matched b{color:var(--ink);font-weight:500;}

/* ---------- expanders ---------- */
[data-testid="stExpander"]{background:var(--panel);border:1px solid var(--line)!important;border-radius:14px;}
[data-testid="stExpander"] summary:hover{color:var(--hit);}
.footer{margin-top:56px;padding-top:18px;border-top:1px solid var(--line);font-family:var(--mono);font-size:12px;color:var(--faint);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;}
/* ---------- sidebar (custom nav) ---------- */
[data-testid="stSidebar"]{background:var(--panel)!important;border-right:1px solid var(--line);}
[data-testid="stSidebarContent"]{padding-top:.4rem;}
[data-testid="stSidebarHeader"]{display:none;}
.side-brand{display:flex;align-items:center;gap:12px;padding:4px 2px 18px 2px;border-bottom:1px solid var(--line);margin-bottom:6px;}
.side-logo{width:38px;height:38px;border-radius:11px;background:var(--hit);color:#0B0D12;display:grid;place-items:center;font-size:19px;box-shadow:0 6px 18px rgba(198,241,53,.25);}
.side-name{font-family:var(--head);font-weight:800;font-size:17px;line-height:1.1;letter-spacing:-.02em;color:var(--ink);}
.side-tag{font-family:var(--mono);font-size:11px;color:var(--faint);margin-top:4px;}
.side-label{font-family:var(--mono);font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--faint);margin:20px 4px 8px 4px;}
[data-testid="stSidebar"] [data-testid="stPageLink"] a{border-radius:10px;padding:10px 12px;border:1px solid transparent;color:var(--dim);transition:background .15s,color .15s,border-color .15s;}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover{background:var(--panel-2);color:var(--ink);}
[data-testid="stSidebar"] [data-testid="stPageLink"] a p{font-weight:500;font-size:14.5px;}
[data-testid="stSidebar"] [class*="st-key-nav-"][class*="-active"] a{background:var(--hit-soft)!important;border-color:rgba(198,241,53,.32)!important;box-shadow:inset 3px 0 0 var(--hit);}
[data-testid="stSidebar"] [class*="st-key-nav-"][class*="-active"] a p,
[data-testid="stSidebar"] [class*="st-key-nav-"][class*="-active"] a span{color:var(--hit)!important;font-weight:600;}
.side-card{background:var(--panel-2);border:1px solid var(--line);border-radius:12px;padding:14px;margin-top:22px;font-family:var(--mono);font-size:12px;color:var(--dim);line-height:1.9;}
.side-card b{color:var(--ink);font-weight:500;}
.side-card .row{display:flex;justify-content:space-between;gap:10px;}
.side-card i{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--hit);box-shadow:0 0 8px var(--hit);margin-right:7px;}
[data-testid="stSidebar"] .stSlider label p{font-size:13px;color:var(--dim);}
[data-testid="stSidebar"] .stButton>button{height:42px;font-size:14px;width:100%;}

/* ---------- form + answer ---------- */
[data-testid="stForm"]{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:20px;}
[data-testid="stForm"] .stTextInput>div>div>input{background:var(--bg)!important;}
[data-testid="stFormSubmitButton"]>button{height:46px;border-radius:12px;background:var(--hit);border:none;padding:0 28px;}
[data-testid="stFormSubmitButton"]>button p{color:#0B0D12;font-weight:700;}
.st-key-answer,.st-key-answer-cached{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--miss);border-radius:14px;padding:18px 22px;}
.st-key-answer-cached{border-left-color:var(--hit);}
[data-testid="stSidebar"] [data-baseweb="select"]>div{background:var(--panel-2);border-color:var(--line-2);border-radius:10px;}
.stTextInput>div,.stTextInput>div>div,.stTextInput>div>div>div{min-height:52px;overflow:visible!important;}
.st-key-startup [data-testid="stElementContainer"],.st-key-startup [data-testid="stSpinner"]{width:100%!important;}
.st-key-startup [data-testid="stSpinner"]{min-height:70vh;display:flex;align-items:center;justify-content:center;}
.st-key-startup [data-testid="stSpinner"]>div{justify-content:center;}
.st-key-startup [data-testid="stSpinner"] p{font-size:1.35rem;font-weight:600;}
/* ---------- responsive ---------- */
@media(max-width:820px){
  .stats{grid-template-columns:repeat(2,1fr);} .steps3{grid-template-columns:1fr;} .hero2 p{font-size:16px;}
}
</style>
"""  # noqa: E501


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def topbar(status: str) -> None:
    _html(
        '<div class="topbar"><div class="wordmark">hybrid<b>·</b>rag</div>'
        f'<div class="chip"><i></i>{escape(status)}</div></div>'
    )


def hero(eyebrow: str, first_line: str, accent: str, sub: str, stats=()) -> None:
    cells = "".join(
        f'<div class="stat"><div class="k">{escape(k)}</div>'
        f'<div class="v">{escape(v)}<small>{escape(u)}</small></div></div>'
        for k, v, u in stats
    )
    grid = f'<div class="stats">{cells}</div>' if cells else ""
    _html(
        f'<div class="hero2"><div class="eyebrow">{escape(eyebrow)}</div>'
        f"<h1>{escape(first_line)}<br><em>{escape(accent)}</em></h1><p>{escape(sub)}</p>{grid}</div>"
    )


def section(number: str, title: str, hint: str = "") -> None:
    note = f'<span class="hint">{escape(hint)}</span>' if hint else ""
    _html(f'<div class="sec"><span class="n">{number}</span><h2>{escape(title)}</h2>{note}</div>')


def steps(items) -> None:
    cards = "".join(
        f'<div class="step"><div class="num">{escape(n)}</div><h3>{escape(t)}</h3>'
        f"<p>{escape(body)}</p></div>"
        for n, t, body in items
    )
    _html(f'<div class="steps3">{cards}</div>')


def pipeline_trace(events) -> None:
    """Show each stage with its latency. Failed stages are amber."""
    nodes = []

    for event in events:
        kind = "" if event.status == "ok" else " miss"
        label = f"{escape(event.stage)} · {event.latency_ms:.0f} ms"
        nodes.append(f'<div class="node{kind}"><i></i>{label}</div>')

    _html(f'<div class="pipe">{"<div class=link></div>".join(nodes)}</div>')


def footer() -> None:
    _html(
        '<div class="footer"><span>Streamlit · BM25 + MiniLM · FlashRank · Groq free tier</span>'
        "<span>Project 2</span></div>"
    )


def sidebar_brand_and_nav(active: str) -> None:
    with st.sidebar:
        _html(
            '<div class="side-brand"><div class="side-logo">'
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0B0D12" '
            'stroke-width="3" stroke-linecap="round"><circle cx="10" cy="10" r="6"/>'
            '<path d="m20 20-5-5"/></svg></div><div><div class="side-name">Hybrid RAG</div>'
            '<div class="side-tag">retrieval assistant</div></div></div>'
            '<div class="side-label">Navigate</div>'
        )

        for key, page, label, icon in (
            ("ask", "app.py", "Ask", ":material/forum:"),
            ("lab", "pages/1_Retrieval_Lab.py", "Retrieval Lab", ":material/science:"),
            ("results", "pages/2_Results.py", "Results", ":material/bar_chart:"),
        ):
            with st.container(key=f"nav-{key}" + ("-active" if active == key else "")):
                st.page_link(page, label=label, icon=icon)


def sidebar_section(label: str) -> None:
    with st.sidebar:
        _html(f'<div class="side-label">{escape(label)}</div>')


def sidebar_status(chunks: int) -> None:
    rows = (
        ("chunks", str(chunks)),
        ("embeddings", "MiniLM / BGE"),
        ("reranker", "FlashRank"),
        ("llm", "Groq"),
    )
    body = "".join(f'<div class="row"><span>{k}</span><b>{v}</b></div>' for k, v in rows)

    with st.sidebar:
        _html(f'<div class="side-card">{body}</div>')
