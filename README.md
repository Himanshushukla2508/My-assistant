MyAssistent

A local AI assistant for PDFs, tasks and emails. No cloud, no API keys, no cost.

I vibe coded this project with Claude to understand the theory behind AI assistants.

Features
Ask questions about PDFs and get answers with page references
Manage tasks in plain English
Summarize emails and draft replies
Confirms before changing or deleting anything
Concepts
Concept	Meaning
Local LLM	Model runs on your computer (Ollama)
RAG	Retrieves PDF passages to answer with sources
Embeddings	Search by meaning (sentence-transformers, Chroma)
Tool calling	Model picks an action
Agent routing	Sends each message to the right module
Memory	Remembers the conversation

Stack: Python, Streamlit, Ollama (qwen3:4b), Chroma, SQLite

Run it

Needs Python 3.10–3.13, Ollama, 8 GB RAM and 6 GB disk.

bash
git clone https://github.com/Himanshushukla2508/My-assistant.git
cd My-assistant
ollama pull qwen3:4b

Windows:

powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1

Linux / macOS:

bash
bash setup.sh
bash run.sh

Open http://localhost:8501

More

See the Project Guide for theory, architecture and troubleshooting.
