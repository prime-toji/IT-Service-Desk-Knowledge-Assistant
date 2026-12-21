#IT Service Desk Knowledge Assistant

This project is a retrieval-augmented generation (RAG) assistant for a fictional company’s IT help desk. Employees can ask questions about VPN setup, password resets, Wi-Fi, MFA, and other common issues. The assistant searches the approved knowledge base and displays the relevant instructions, a recommended next step, and the source document.

The app uses LangChain to split and index documents and ChromaDB to store and search local embeddings. In Gemini mode, Gemini selects a supporting passage from the search results. Python formats the approved instructions and citations, and Streamlit displays them in the chat.
Features
- Reads TXT and text-based PDF guides and replaces outdated passages when a document is re-indexed.
- Remembers the current topic for follow-up questions like “What if that does not work?”
- Flags explicitly marked policy conflicts and uses the newest guide when its date clearly establishes priority.
- Prioritizes approved security guidance for phishing reports.
- Directs employees to the service desk when the guides do not support an answer.
- Includes 12 evaluation cases and 12 automated tests covering retrieval, citations, follow-ups, and other core behaviors.
Tech stack · Python, Streamlit, LangChain, ChromaDB, Google Gemini, pytest
