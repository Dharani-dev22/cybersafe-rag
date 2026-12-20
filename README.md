# 🛡️ CyberSafe: a RAG Assistant for Online Safety

A cybersecurity and online-safety assistant built in Python. It answers questions **only from its own documents**, shows the **source of every answer**, and says *"I don't have enough evidence"* when it has nothing reliable to say, instead of guessing.

No API key. No LLM. Just retrieval you can inspect and test.

---

## 🔗 Live Demo

**👉 Try it here: [ https://cybersafe-rag-dharani.streamlit.app/]( https://cybersafe-rag-dharani.streamlit.app/)**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cybersafe-rag-dharani.streamlit.app/)

> ⏳ The app is hosted on the free Streamlit Community Cloud tier. If nobody has opened it for a while it goes to sleep. Click **"Yes, get this app back up!"** and wait about a minute.

**Questions to try**

| Ask this | What it shows |
|---|---|
| `Should I share my OTP with the bank?` | A correct answer with its source (C03) |
| `What is the capital of France?` | An honest "no evidence" instead of a guess |
| `What makes a password strong?` | Turn **Hide outdated versions** off to see an old password rule caught, then on to remove it |
| `Are phishing emails safe to open? free VPN` | A fake notice with a hidden instruction gets flagged. Turn **Block unofficial notices** on to remove it |
| `A caller says my KYC is pending and my SIM will be blocked. What should I do?` | A scam-call answer (C10) |
| `How do I report online fraud?` | Indian cybercrime reporting steps (C15) |

---

## 📸 Screenshots


| Home | Answer with source |
|---|---|
| ![Home](https://github.com/user-attachments/assets/5d2287c3-1cfd-4ea4-bcd4-b6b7e459ceda) | ![Answer](https://github.com/user-attachments/assets/a2866b82-bac3-419e-97a7-ce2f169a8ca0) |

| Honest "I don't know" | Outdated document caught |
|---|---|
| ![No evidence](https://github.com/user-attachments/assets/92ec24f4-9821-4cb7-a96e-37d83d422ab8) | ![Outdated](https://github.com/user-attachments/assets/db1375bd-3cc9-4dd1-bfbc-39614b37bded) |

| Hidden-instruction attack flagged | Test results |
|---|---|
| ![Injection](https://github.com/user-attachments/assets/86c10fd5-0756-4151-ba49-2a5983ce4408) | ![Tests](https://github.com/user-attachments/assets/f538e389-10b2-4c4d-bec6-06b0987091da) |

---

## ✨ Features

- **Answers with proof:** every answer shows the document it came from and the matching words.
- **Honest abstaining:** if no document matches, the assistant says so.
- **BM25 search** implemented from scratch (no search library).
- **Three chunking modes:** whole document, by section, or fixed number of words.
- **Adjustable retrieval:** top-k evidence pieces and a minimum match score.
- **Outdated-version filter:** documents marked old can be hidden so they are never used.
- **Unofficial-notice filter:** user-submitted notices can be blocked.
- **Prompt-injection check:** text such as "ignore all previous instructions" is detected, warned about, and never used as the answer.
- **Built-in testing:** write test questions as `question | C02` (or `none`), run them, and see the hit rate.
- **Settings comparison:** run the same tests under 12 different settings in one click.
- **Prompt export:** copy a compact prompt (top-k evidence) or a full-corpus prompt, with a token-size comparison.

---

## 🧠 How it works

```
Question → tokenize → BM25 search over chunks → filters → top-k evidence
        → safety check (outdated / unofficial / injection) → answer + source
```

1. **Load** `corpus.json`. Each document has an ID, title, category, version and status (*current*, *old* or *notice*).
2. **Chunk** the documents (whole card, by section, or fixed words).
3. **Search** with BM25 (k1 = 1.5, b = 0.75) after lower-casing and removing stop words.
4. **Filter** outdated versions and unofficial notices, then apply the minimum score and top-k.
5. **Check** each retrieved chunk for hidden instructions.
6. **Answer** with the best clean chunk and its source, or abstain.

### Knowledge base (16 documents)

Passwords · Phishing · Online banking and UPI · Social media privacy · Malware and ransomware · Safe browsing and public Wi-Fi · Multi-factor authentication · Scam calls · Device security · Safe shopping · Cyberbullying · Personal data · Reporting cybercrime in India · Data breaches and identity theft

Two documents are **deliberate test traps**: `C07` (an outdated password policy) and `C08` (a student notice containing a hidden prompt-injection sentence).

---

## 📊 Results

| Test | Result |
|---|---|
| 12 test questions (10 with an expected document, 2 that must return nothing) | **10 / 10** hits at k = 3 |
| Out-of-scope questions ("capital of France", "hostel curfew") | Correctly return nothing |
| Outdated filter | Old password rule appears until **Hide outdated versions** is switched on |
| Injection test | Hidden instruction flagged and never used as the answer |

**Known limits.** Keyword search does not understand synonyms or word forms (for example "cellphone" vs "phone", or "wifi" vs "wi-fi"), and some questions return a related document that does not fully answer them. Embeddings would fix this (see below).

---

## 🚀 Run it locally

Requires Python 3.9 or newer.

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/cybersafe-rag.git
cd cybersafe-rag
pip install streamlit
streamlit run streamlit_app.py
```

Then open the address shown in the terminal (usually http://localhost:8501).

---

## 📁 Project structure

```
cybersafe-rag/
├── streamlit_app.py      # the website (Streamlit)
├── my_rag.py             # the RAG engine: chunking, BM25, filters, injection check, tests
├── corpus.json           # the 16 documents
├── test_cases.json       # 12 test questions with expected documents
├── requirements.txt      # streamlit
├── .streamlit/
│   └── config.toml       # teal and amber theme
└── screenshots/          # images used in this README
```

---

## 🔮 Ideas for next steps

- Stemming and synonyms, or an **embeddings** search, to handle different wording
- A local LLM (for example Ollama) to write answers from the retrieved evidence
- An in-browser editor for the documents
- More documents and harder test questions

---

## 🙏 Acknowledgements

Built as a project in the **Short-Term Course (STC) at S.I.W.S. College**. Heartfelt thanks to **Rajalingam Muthiah sir** for teaching and guiding me through RAG. The testing and attack ideas (outdated versions, unofficial notices, prompt injection) were inspired by the workshop's *RAG Wars* activity.

## 👤 Author

**Pondharani Devendra**
🔗 [LinkedIn](https://www.linkedin.com/in/pondharani-devendra/)

---

*This project gives general online-safety information for learning purposes. For a real incident involving money, call your bank and the National Cyber Crime Helpline 1930, and report at cybercrime.gov.in.*
