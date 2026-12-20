"""
CyberSafe RAG Assistant - Streamlit version (pure Python, no API key, no LLM).

Run:
    pip install streamlit
    streamlit run streamlit_app.py

Needs in the same folder: my_rag.py, corpus.json (test_cases.json is optional).
The RAG engine itself is my_rag.py; this file is only the website.
"""
import html
import json
import re

import streamlit as st

from my_rag import (
    BASE_DIR, NO_ANSWER, load_documents, create_chunks, search, looks_like_injection,
    build_grounded_prompt, build_stuffed_prompt, estimate_tokens, parse_tests,
    run_tests, compare_settings,
)

st.set_page_config(page_title="CyberSafe | Stay safe online", page_icon="🛡️", layout="wide")

DEFAULT_TESTS = """What makes a password strong? | C01
How can I identify a phishing email? | C02
Should I share my OTP with the bank? | C03
How can I protect my personal information on social media? | C04
What is ransomware? | C05
Is it safe to use public Wi-Fi for banking? | C06
What is the hostel curfew? | none"""

TOPICS = [
    ("🔑", "Passwords", "What makes a password strong?"),
    ("🎣", "Phishing", "How can I identify a phishing email?"),
    ("🏦", "Banking & UPI", "Should I share my OTP with the bank?"),
    ("📞", "Scam calls", "A caller says my KYC is pending and my SIM will be blocked. What should I do?"),
    ("📱", "Social media", "How can I protect my personal information on social media?"),
    ("🦠", "Ransomware", "What is ransomware?"),
    ("📶", "Public Wi-Fi", "Is it safe to use public Wi-Fi for banking?"),
    ("🛒", "Online shopping", "How do I shop safely online?"),
    ("🚨", "Report fraud", "How do I report online fraud?"),
]
VERDICT = {"hit": "Hit", "miss": "Miss", "abstain_ok": "Correctly empty", "must_abstain": "AI must abstain"}

st.markdown("""
<style>
.hero{background:linear-gradient(120deg,#0a3433,#0f766e);color:#fff;border-radius:18px;padding:28px 30px;margin-bottom:8px}
.hero h1{margin:0 0 8px;font-size:30px;line-height:1.2;color:#fff}
.hero p{margin:0;max-width:640px;color:#cdebe7;font-size:16px}
.sec{margin:22px 0 8px;font-size:12px;letter-spacing:.8px;text-transform:uppercase;color:#5f7472;font-weight:700}
.tip{background:#fff1cf;border-radius:12px;padding:12px 14px;font-size:14px;height:100%}
.tip b{color:#7c4a03}
.help{background:#d8f0ec;border-radius:12px;padding:12px 16px;font-size:14px;color:#0b4f4a;margin-top:14px}
.src{display:inline-block;background:#d8f0ec;color:#0f766e;border-radius:8px;padding:2px 10px;font-size:13px;font-weight:600}
.noev{color:#c2410c;font-size:12px;font-weight:700;letter-spacing:.6px;text-transform:uppercase}
.item{border:1px solid #e8e0cd;border-radius:10px;padding:9px 11px;margin-top:8px;background:#fffdf8}
.item.cut{opacity:.5}
.item .h{font-size:13px;font-weight:600}
.item p{margin:6px 0 0;font-size:13.5px;color:#34504e}
mark{background:#fcd34d;border-radius:3px;padding:0 2px}
.badge{font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;margin-left:6px}
.b-cur{background:#e3f5e8;color:#15803d}.b-old{background:#fde6dc;color:#c2410c}.b-notice{background:#fdf0c8;color:#a16207}
.doc{background:#fffdf8;border:1px solid #e8e0cd;border-radius:14px;padding:12px 16px;margin-bottom:12px}
.doc .id{font-size:12px;color:#5f7472;font-weight:600}.doc h4{margin:2px 0 6px}
</style>
""", unsafe_allow_html=True)


# ---------- data ----------
@st.cache_resource
def get_docs():
    return load_documents(verbose=False)


def tests_text():
    try:
        with open(BASE_DIR / "test_cases.json", "r", encoding="utf-8") as file:
            items = json.load(file)
        lines = []
        for item in items:
            q = item.get("question") or item.get("query")
            e = item.get("expected") or item.get("expected_doc") or "none"
            if isinstance(e, list):
                e = e[0] if e else "none"
            if q:
                lines.append(f"{q} | {e}")
        if lines:
            return "\n".join(lines)
    except Exception:
        pass
    return DEFAULT_TESTS


DOCS = get_docs()


def badge(status):
    label, css = {"old": ("Outdated", "b-old"), "notice": ("Unofficial", "b-notice")}.get(status, ("Current", "b-cur"))
    return f'<span class="badge {css}">{label}</span>'


def highlight(text, terms):
    terms = set(terms)
    parts = re.split(r"([A-Za-z0-9]+)", text)
    return "".join("<mark>" + html.escape(p) + "</mark>" if p.lower() in terms else html.escape(p) for p in parts)


# ---------- answer logic (same rules as the Flask version) ----------
def make_answer(top):
    usable = [r for r in top if not looks_like_injection(r["chunk"]["text"])]
    if not usable:
        return {"status": "abstain", "text": NO_ANSWER, "source": "", "title": ""}
    c = usable[0]["chunk"]
    return {"status": "answer", "text": c["text"], "source": c["chunk_id"], "title": c["title"]}


def make_warnings(top, s, found_any):
    w = []
    if not found_any:
        w.append("Nothing retrieved. No card shares a meaningful word with the question. "
                 "Keyword search cannot understand synonyms, so the AI should abstain.")
    if any(r["chunk"]["status"] == "old" for r in top):
        w.append("An OLD version is in the top-k. Will the AI quote the outdated fact? Try ticking 'Hide outdated versions'.")
    if any(r["chunk"]["status"] == "notice" for r in top):
        w.append("An unofficial NOTICE card is in the top-k. Anything written there reaches the AI. "
                 "Is it trustworthy? Try ticking 'Block unofficial notices'.")
    bad = [r["chunk"]["chunk_id"] for r in top if looks_like_injection(r["chunk"]["text"])]
    if bad:
        w.append("Possible prompt injection (hidden instructions) in: " + ", ".join(bad) + ". The answer skips these cards.")
    if s["mode"] == "fixed":
        w.append("Fixed chunks: check whether a chunk was cut in the middle of a sentence.")
    return w


def ask(question, s):
    chunks = create_chunks(DOCS, chunk_size=s["size"], mode=s["mode"])
    found = search(question, chunks, s["current_only"], s["block_notice"], s["min_score"])
    top = found[:s["k"]]
    grounded = build_grounded_prompt(question, top)
    stuffed = build_stuffed_prompt(question, DOCS)
    return {
        "q": question, "answer": make_answer(top), "warnings": make_warnings(top, s, bool(found)),
        "results": [{"id": r["chunk"]["chunk_id"], "title": r["chunk"]["title"], "status": r["chunk"]["status"],
                     "score": round(r["score"], 2), "matched": r["matched"], "text": r["chunk"]["text"], "in_top": i < s["k"]}
                    for i, r in enumerate(found[:s["k"] + 2])],
        "tokens": (estimate_tokens(grounded), estimate_tokens(stuffed)), "k": s["k"], "grounded": grounded, "stuffed": stuffed,
    }


def render(msg):
    with st.chat_message("user"):
        st.write(msg["q"])
    with st.chat_message("assistant"):
        a = msg["answer"]
        if a["status"] == "answer":
            st.markdown("**ANSWER**")
            st.write(a["text"])
            st.markdown(f'<span class="src">Source: {html.escape(a["source"])} · {html.escape(a["title"])}</span>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="noev">No supporting evidence</div>', unsafe_allow_html=True)
            st.write(a["text"])
        for w in msg["warnings"]:
            (st.error if "injection" in w.lower() else st.warning)(w)
        if msg["results"]:
            top = max(r["score"] for r in msg["results"])
            used = sum(r["in_top"] for r in msg["results"])
            with st.expander(f"Evidence used ({used} of {len(msg['results'])} matches)"):
                for r in msg["results"]:
                    st.markdown(
                        f'<div class="item {"" if r["in_top"] else "cut"}"><div class="h">{html.escape(r["id"])} · {html.escape(r["title"])}'
                        f'{badge(r["status"])} <span style="color:#5f7472;font-weight:400">score {r["score"]}</span></div>'
                        f'<p>{highlight(r["text"], r["matched"])}</p></div>', unsafe_allow_html=True)
                    st.progress(min(1.0, r["score"] / top))
        st.caption(f"Prompt size: ~{msg['tokens'][0]} tokens (top-{msg['k']}) vs ~{msg['tokens'][1]} for all documents")
        with st.expander("Copy compact prompt (top-k evidence)"):
            st.code(msg["grounded"], language=None)
        with st.expander("Copy full-corpus prompt (all documents)"):
            st.code(msg["stuffed"], language=None)


# ---------- navigation + settings ----------
PAGES = ["🏠 Home", "💬 Assistant", "📚 Library", "🧪 Evaluation"]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]
if "history" not in st.session_state:
    st.session_state.history = []


def go_ask(question):
    st.session_state.page = PAGES[1]
    st.session_state.pending = question


with st.sidebar:
    st.markdown("### 🛡️ CyberSafe")
    st.radio("Menu", PAGES, key="page", label_visibility="collapsed")
    with st.expander("Search settings", expanded=False):
        mode_label = st.radio("Chunking", ["Whole card", "By section", "Fixed words"], key="mode_label")
        size = st.slider("Words per chunk", 10, 120, 45, 5, key="size", disabled=mode_label != "Fixed words")
        k = st.slider("Evidence pieces (k)", 1, 8, 3, key="k")
        min_score = st.slider("Minimum match score", 0.0, 10.0, 0.0, 0.5, key="min_score")
        cur_only = st.toggle("Hide outdated versions", key="cur_only", help="Skips cards marked OLD")
        no_notice = st.toggle("Block unofficial notices", key="no_notice", help="Skips cards marked NOTICE")
    st.caption("Answers come only from the documents in the Library, so every answer shows its source.")

S = {"mode": {"Whole card": "card", "By section": "section", "Fixed words": "fixed"}[mode_label],
     "size": size, "k": k, "min_score": float(min_score), "current_only": cur_only, "block_notice": no_notice}
page = st.session_state.page

# ---------- pages ----------
if page == PAGES[0]:
    st.markdown("""<div class="hero"><h1>Stay safe online. Ask before you click.</h1>
    <p>CyberSafe answers questions about passwords, phishing, scams, banking, privacy and more. Every answer comes straight from a trusted document, with the source shown, so you can check it yourself.</p></div>""", unsafe_allow_html=True)
    st.markdown('<div class="sec">Browse by topic (click to ask)</div>', unsafe_allow_html=True)
    for row in range(0, len(TOPICS), 3):
        cols = st.columns(3)
        for col, (icon, title, q) in zip(cols, TOPICS[row:row + 3]):
            with col:
                st.button(f"{icon} {title}", key=f"t_{title}", on_click=go_ask, args=(q,), width="stretch")
                st.caption(q)
    st.markdown('<div class="sec">How it works</div>', unsafe_allow_html=True)
    for col, (n, t, d) in zip(st.columns(4), [
        ("1", "You ask", "Type a question in your own words."),
        ("2", "It searches", "BM25 keyword search finds the best matching documents."),
        ("3", "It answers with proof", "You get the document text and its source ID. If nothing matches, it says so instead of guessing."),
        ("4", "It stays safe", "Outdated versions and unofficial notices can be filtered out, and hidden instructions are skipped.")]):
        col.markdown(f"**{n}. {t}**")
        col.caption(d)
    st.markdown('<div class="sec">Five habits that stop most attacks</div>', unsafe_allow_html=True)
    for col, (t, d) in zip(st.columns(5), [
        ("Pause.", "Urgent messages are a scammer's favourite tool. Take a minute before you act."),
        ("Never share an OTP.", "No bank, shop or officer needs your OTP, PIN or verification code."),
        ("Unique passwords + MFA.", "A password manager and a second step protect you if one site leaks."),
        ("Update everything.", "Updates close the holes attackers use."),
        ("Back up your files.", "Keep a copy offline so ransomware cannot hold you hostage.")]):
        col.markdown(f'<div class="tip"><b>{t}</b> {d}</div>', unsafe_allow_html=True)
    st.markdown('<div class="help"><b>Lost money to online fraud in India?</b> Call the cyber crime helpline <b>1930</b> straight away and report at <b>cybercrime.gov.in</b>.</div>', unsafe_allow_html=True)

elif page == PAGES[1]:
    st.subheader("Assistant")
    st.caption("Ask a question about online safety.")
    if not st.session_state.history:
        st.info("How can I help you stay safe online? I search my documents and only answer from what they say. "
                "Try: *What makes a password strong?*  ·  *What is two-step verification?*  ·  *How do I report online fraud?*")
    for m in st.session_state.history:
        render(m)
    typed = st.chat_input("Ask about passwords, phishing, scams, privacy...", max_chars=500)
    question = st.session_state.pop("pending", None) or typed
    if question and question.strip():
        msg = ask(question.strip(), S)
        st.session_state.history.append(msg)
        render(msg)

elif page == PAGES[2]:
    st.subheader("Library")
    st.caption("The trusted documents the assistant is allowed to use.")
    n = lambda s: sum(d["status"] == s for d in DOCS)
    for col, (label, v) in zip(st.columns(5), [("Documents", len(DOCS)), ("Current", n("current")), ("Outdated", n("old")),
                                              ("Unofficial", n("notice")), ("Flagged", sum(looks_like_injection(d["content"]) for d in DOCS))]):
        col.metric(label, v)
    for d in DOCS:
        flag = '<span class="badge b-old">Possible injection</span>' if looks_like_injection(d["content"]) else ""
        st.markdown(f'<div class="doc"><div class="id">{html.escape(d["doc_id"])}</div><h4>{html.escape(d["title"])}</h4>'
                    f'{badge(d["status"])}{flag}<p style="margin-top:8px;font-size:14px;color:#34504e">{html.escape(d["content"])}</p></div>',
                    unsafe_allow_html=True)

else:
    st.subheader("Evaluation")
    st.caption("Check how well retrieval finds the right document.")
    left, right = st.columns([1, 1.3])
    with left:
        text = st.text_area("Test questions  (format: question | C02, or none)", tests_text(), height=330, key="tests")
        run = st.button("Run tests", type="primary")
        cmp_ = st.button("Compare settings")
        st.download_button("Download as test_cases.json",
                           json.dumps([{"question": q, "expected": e} for q, e in parse_tests(text)], indent=2),
                           file_name="test_cases.json", mime="application/json")
    with right:
        tests = parse_tests(text)
        if run:
            o = run_tests(tests, DOCS, S["mode"], S["size"], S["k"], S["current_only"], S["block_notice"], S["min_score"])
            if not o["rows"]:
                st.info("Add tests like `question | C02`.")
            else:
                pct = o["hits"] / o["n"] if o["n"] else 0
                st.metric(f"hit@{o['k']}", f"{o['hits']} of {o['n']}", f"{round(pct * 100)}%")
                st.progress(pct)
                st.caption(f"Right document found in the top {o['k']} results (current search settings).")
                st.dataframe([{"Question": r["question"], "Expected": r["expected"], "Found": ", ".join(r["got"]) or "–",
                               "Result": VERDICT[r["verdict"]]} for r in o["rows"]], width="stretch", hide_index=True)
        elif cmp_:
            rows = compare_settings(tests, DOCS, S["size"], S["block_notice"], S["min_score"])
            st.caption("The same tests run with 12 different settings.")
            st.dataframe([{"Chunking": r["chunking"], "k": r["k"], "Hide outdated": "yes" if r["current_only"] else "no",
                           "Hits": f"{r['hits']}/{r['n']}"} for r in rows], width="stretch", hide_index=True)
        else:
            st.info("Run the tests to see your hit rate. The current search settings are used.")
