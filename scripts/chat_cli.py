"""Chat with the assistant in the terminal (no browser). Good for testing the agent.

Usage:
    .venv\\Scripts\\python.exe scripts\\chat_cli.py
Commands: /new (new conversation), /quit (exit). Answer "yes" or "no" to confirmations.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assistant.agent.agent import Assistant  # noqa: E402
from assistant.logging_setup import configure_logging  # noqa: E402


def main() -> int:
    """Read a line, send it to the agent, print the reply; repeat until /quit."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emojis on Windows consoles
    configure_logging()
    assistant = Assistant()
    conversation_id = assistant.store.create("Terminal chat")
    print("MyAssistent (terminal). Type /new for a new chat, /quit to exit.\n")
    while True:
        try:
            text = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text in ("/quit", "/exit"):
            return 0
        if text == "/new":
            conversation_id = assistant.store.create("Terminal chat")
            print("(new conversation)\n")
            continue
        result = assistant.handle_message(conversation_id, text)
        tools = f"  [tools: {', '.join(result.tools_used)}]" if result.tools_used else ""
        print(f"\nassistant ({result.module}){tools} >\n{result.reply}\n")


if __name__ == "__main__":
    sys.exit(main())
