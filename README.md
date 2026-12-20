# CyberSafe RAG Assistant (Streamlit version)

A cybersecurity and online-safety assistant built in Python. It answers only from its own documents, shows the source of every answer, and says "I don't have enough evidence" when nothing matches. No API key and no LLM are needed.

Run it:
    pip install streamlit
    streamlit run streamlit_app.py

Files: streamlit_app.py (website), my_rag.py (RAG engine: chunking, BM25 search, filters, injection check, tests), corpus.json (16 documents), test_cases.json (12 tests).
