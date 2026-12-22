# MyAssistent

A private AI assistant that runs **entirely on your own computer**. From one chat window you can:

- 📄 **Chat with your PDFs**: ask questions and get answers with file and page references, plus summaries and key points.
- ✅ **Manage tasks in plain English**: "remind me to submit the report by Friday 5pm, high priority".
- ✉️ **Get help with emails**: paste an email to get a summary, urgency, category, action items and a reply draft.
- 💬 **Use one chat for everything**: it works out what you want, picks the right tool, remembers the conversation, and **asks before changing or deleting anything**.

No cloud, no API keys, no cost. The AI model runs locally through [Ollama](https://ollama.com).

> 📘 **New to this?** Read [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md), also available as [Word](docs/PROJECT_GUIDE.docx) and [PDF](docs/PROJECT_GUIDE.pdf). It explains every concept, the architecture and each workflow in simple language.

---

## How it works

```
You type a message
      │
      ▼
 Router ──── which part is it about? documents / tasks / email / general
      │
      ▼
 Local AI model (Ollama) ── sees only that part's tools and picks one
      │
      ▼
 Safety check ── a change or delete? → asks you "yes / no" first
      │
      ▼
 The tool runs (search PDFs, save a task, analyze an email...) → the answer appears
```

---

## Requirements

| What | Minimum | Notes |
|---|---|---|
| OS | Windows 10/11, Linux or macOS | Native Windows: no WSL or Docker needed |
| Python | 3.10 – 3.13 | **3.12 recommended.** 3.14 may lack wheels for some AI packages |
| RAM | 8 GB (16 GB recommended) | |
| GPU | Optional | A 4 GB NVIDIA laptop GPU is enough for `qwen3:4b`. Without a GPU it runs on the CPU, more slowly |
| Disk | ~6 GB free | Python packages ~2 GB, chat model ~2.5 GB, embedding model ~90 MB |
| Ollama | Latest | <https://ollama.com/download> |

---

## Setup on Windows

Run these in **PowerShell**, inside the project folder.

**1. Install Ollama** from <https://ollama.com/download>, then download the chat model (~2.5 GB, one time):

```powershell
ollama pull qwen3:4b
```

**2. Install the Python packages.** This creates a `.venv` folder and a `.env` settings file:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Add `-Dev` to also install the test runner. If you have several Pythons, the script picks 3.12 first.

**3. Check the setup:**

```powershell
.\.venv\Scripts\python.exe scripts\check_setup.py --embeddings
```

The first run downloads the small embedding model (~90 MB). After that, everything works offline.

**4. Start the app.** Your browser opens at <http://localhost:8501>:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Stop it with `Ctrl + C` in the terminal.

## Setup on Linux / macOS

```bash
ollama pull qwen3:4b
bash setup.sh            # add --dev for pytest
.venv/bin/python scripts/check_setup.py --embeddings
bash run.sh
```

---

## Using it

| Page | What you do there |
|---|---|
| **Chat** (main) | Talk to the assistant. Upload PDFs from the sidebar. Confirm or cancel risky actions with the buttons (or type *yes* / *no*). |
| **Documents** | Upload PDFs, see the library, summarize, list key points, ask questions with sources, delete. |
| **Tasks** | Add, filter, complete, edit and delete tasks. The **Daily summary** tab gives a plan for today. |
| **Emails** | Paste or upload (`.eml` / `.txt`) an email, see the analysis, draft replies, turn action items into tasks. |
| **System** | Ollama status, installed models, your data counts, settings, recent tool calls and the log. |

### Things to try in the chat

```
What can you do?
What does my document say about photosynthesis?
Summarize the physics notes
Give me the key points of document #2

Add a task to call the bank tomorrow 10am
Remind me to submit the report by next Friday, high priority
Show my overdue tasks
Mark the bank task as done          → asks for confirmation
Delete task #3                      → asks for confirmation
Give me my daily summary

Summarize this email:
From: Priya <priya@example.com>
Subject: Project review
Hi, can you send the slides by Thursday and confirm the meeting room? Thanks
Draft a friendly reply saying I'll send them Wednesday
Add its action items as tasks       → asks for confirmation
```

---

## Settings

All settings live in `.env` (created from [.env.example](.env.example), where every option is explained). Restart the app after changing them. The ones you are most likely to change:

| Setting | Default | What it does |
|---|---|---|
| `ASSISTANT_CHAT_MODEL` | `qwen3:4b` | The Ollama model. Try `llama3.2:3b` (faster) or `qwen3:8b` (smarter, slower) |
| `ASSISTANT_DISABLE_THINKING` | `true` | Turns off Qwen3's slow hidden "thinking" step |
| `ASSISTANT_NUM_CTX` | `4096` | How much text the model reads at once. Bigger = slower and more GPU memory |
| `ASSISTANT_EMBEDDING_BACKEND` | `sentence-transformers` | `sentence-transformers` (CPU) or `ollama` |
| `ASSISTANT_TOP_K` | `4` | How many PDF passages are used per question |
| `ASSISTANT_ROUTER_MODE` | `hybrid` | `hybrid`, `llm` or `keywords` (see the guide) |
| `ASSISTANT_DATE_ORDER` | `DMY` | How `05/06/2026` is read: `DMY`, `MDY` or `YMD` |
| `ASSISTANT_USER_NAME` | *(empty)* | Your name, to sign email reply drafts |

### Tips for a small GPU (for example a 40 W, 4 GB laptop GPU)

- Keep the charger plugged in and Windows power mode on **Best performance**. Laptop GPUs slow down on battery.
- Stay with `qwen3:4b` and thinking off. Measure the speed with `ollama run qwen3:4b --verbose` and look at the *eval rate*: 15+ tokens/s feels fine.
- If it is too slow, switch to `llama3.2:3b`.
- Embeddings run on the CPU on purpose, which leaves the GPU's memory for the chat model.
- Summaries of long PDFs take minutes (the model reads them section by section). They are saved, so the second time is instant.

---

## Running the tests

The tests use fake versions of the AI model, the embeddings and the vector store, so they need **no Ollama, no GPU and no internet**.

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Dev
```

```powershell
.\.venv\Scripts\python.exe -m pytest
```

---

## Project structure

```
MyAssistent/
├── app.py                  Chat page (start here: streamlit run app.py)
├── pages/                  Documents, Tasks, Emails, System pages
├── assistant/              All the logic (a Python package)
│   ├── config.py           Settings from .env
│   ├── db.py, models.py    SQLite database and its tables
│   ├── llm.py              Talking to Ollama (chat, tools, structured output)
│   ├── prompts.py          Every instruction sent to the model
│   ├── documents/          Module 1: PDF reading, chunking, embeddings, Chroma, RAG
│   ├── tasks/              Module 2: tasks and date understanding
│   ├── mail/               Module 3: email parsing, analysis, replies
│   ├── agent/              Module 4: router, tools, memory, the agent loop
│   └── ui/                 Shared Streamlit helpers
├── scripts/                check_setup.py, ingest_folder.py, chat_cli.py
├── tests/                  pytest tests with fakes
├── docs/                   The full guide (.md, .docx, .pdf) and build_docs.py, which rebuilds it
├── data/                   Your data (created at runtime, not in git)
├── logs/                   Log files
├── setup.ps1 / setup.sh    One-time setup
└── run.ps1 / run.sh        Start the app
```

### Extra scripts

```powershell
.\.venv\Scripts\python.exe scripts\ingest_folder.py "C:\path\to\pdfs" --recursive
```

```powershell
.\.venv\Scripts\python.exe scripts\chat_cli.py
```

```powershell
powershell -ExecutionPolicy Bypass -File .\docs\build_docs.ps1
```

The first adds every PDF in a folder. The second chats in the terminal, which is handy for testing the agent. The third rebuilds the Word and PDF copies of the guide after you edit `docs/PROJECT_GUIDE.md` (it needs no packages; the PDF is printed by Microsoft Edge).

---

## Privacy

- The AI model, the embeddings, the database and your files all stay on your computer (`data/`).
- Streamlit usage statistics and Chroma telemetry are switched off.
- The only downloads are one-time: Python packages, the Ollama model and the embedding model.
- Emails are **never sent**. Replies are drafts you copy yourself.
- To delete everything, stop the app and delete the `data/` folder.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `running scripts is disabled on this system` | Start scripts with `powershell -ExecutionPolicy Bypass -File .\setup.ps1` |
| "Cannot reach Ollama" | Start the Ollama app (tray icon) or run `ollama serve` |
| "The model 'qwen3:4b' is not installed" | `ollama pull qwen3:4b` |
| Setup says Python was not found | Install Python 3.12 from python.org and tick **Add python.exe to PATH**, or pass `-Python "C:\path\to\python.exe"` |
| Package install fails on Python 3.14 | Use Python 3.12; the script picks it automatically if installed |
| Answers are very slow | See the small-GPU tips above; try `ASSISTANT_CHAT_MODEL=llama3.2:3b` |
| "(almost) no selectable text" on upload | It is a scanned PDF. OCR is not supported yet |
| The wrong tool is picked | Name the thing more clearly ("task", "document", "email"), or try `qwen3:8b` |
| Search seems broken after changing the embedding model | Documents page → Maintenance → **Re-index all documents** |
| Something else | Check the **System** page and `logs/assistant.log` |

More detail is in [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md#14-troubleshooting).

---

## Known limitations and ideas for later

- Replies appear when complete (no word-by-word streaming yet).
- No OCR for scanned PDFs; no Word/Excel files yet.
- No direct Gmail/Outlook connection: emails are pasted or uploaded.
- Single user, local only. There is no login, so do not expose port 8501 to a network.
- Ideas: streaming replies, OCR (Tesseract), a reminder notification for due tasks, a FastAPI backend with a web frontend.
