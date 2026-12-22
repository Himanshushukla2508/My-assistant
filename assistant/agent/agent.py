"""The agent: the loop that turns a chat message into an answer or an action.

For each message:
  1. If an action is waiting for confirmation, "yes" runs it and "no" cancels it.
     Any other message drops it and is handled normally.
  2. Route the message to one module (documents / tasks / email / general).
  3. Ask the model, giving it only that module's tools.
  4. The model either answers in text (done) or asks for tool calls.
  5. Check every tool call: unknown tool or bad arguments -> tell the model
     and let it try again (up to ASSISTANT_MAX_TOOL_ROUNDS times).
  6. Safe calls run now. Risky calls (update, delete, several creates) are
     NOT run: their preview is saved and the user is asked to confirm.
  7. Tool results become the reply. Everything is saved to the conversation.

The model never touches the database. It can only ask; this code decides.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from assistant import prompts
from assistant.agent.memory import ConversationStore
from assistant.agent.router import Router
from assistant.agent.services import Services
from assistant.agent.tools import TOOLS, Prepared, Tool, ToolContext, describe_arguments, tools_for_module
from assistant.config import Settings, get_settings
from assistant.errors import AssistantError
from assistant.llm import ToolCall

log = logging.getLogger(__name__)

_YES = re.compile(
    r"^\s*(yes|y|yeah|yep|yup|sure|ok|okay|confirm|confirmed|do it|go ahead|proceed|haan|han|ji)"
    r"(\s+please)?[\s!.]*$",
    re.IGNORECASE,
)
_NO = re.compile(
    r"^\s*(no|n|nope|nah|cancel|stop|don'?t|abort|never ?mind|nahi|nahin)(\s+thanks)?[\s!.]*$",
    re.IGNORECASE,
)
_MAX_CALLS_PER_REPLY = 6


@dataclass
class AgentResult:
    """The reply to one message, plus what kind of reply it is (for the UI)."""

    reply: str
    kind: str = "answer"  # answer | confirm | error
    module: str = "general"
    tools_used: list[str] = field(default_factory=list)

    def meta(self) -> dict[str, Any]:
        """Small facts saved with the message: kind, module and tools used."""
        return {"kind": self.kind, "module": self.module, "tools": list(self.tools_used)}


@dataclass
class _Planned:
    """A tool call that passed the checks and may run."""

    tool: Tool
    args: Any  # the validated Pydantic arguments


@dataclass
class _Problem:
    """A tool call that failed the checks, with the reason (sent back to the model)."""

    name: str
    message: str


def _short_validation(exc: ValidationError) -> str:
    """A short, readable version of a Pydantic error (at most 3 problems)."""
    parts = []
    for error in exc.errors()[:3]:
        where = ".".join(str(p) for p in error.get("loc", ())) or "arguments"
        parts.append(f"{where}: {error.get('msg', 'invalid')}")
    return "; ".join(parts)


class Assistant:
    """The chat agent. One instance serves every conversation."""

    def __init__(
        self,
        services: Services | None = None,
        store: ConversationStore | None = None,
        settings: Settings | None = None,
        router: Router | None = None,
    ) -> None:
        """Keep the services and the conversation store (tests pass in fakes)."""
        self.settings = settings or get_settings()
        self.services = services or Services()
        self.store = store or ConversationStore()
        self._router = router

    @property
    def router(self) -> Router:
        """The router, created the first time it is needed."""
        if self._router is None:
            self._router = Router(self.services.llm, self.settings.router_mode)
        return self._router

    # ------------------------------------------------------------------ public API

    def pending(self, conversation_id: int) -> dict[str, Any] | None:
        """The action waiting for confirmation in this conversation, if any."""
        return self.store.get_state(conversation_id).get("pending")

    def handle_message(self, conversation_id: int, text: str, now: datetime | None = None) -> AgentResult:
        """Process one user message and return the assistant's reply (also saved)."""
        text = (text or "").strip()
        if not text:
            return AgentResult("Please type a message.", kind="error")
        now = (now or datetime.now()).replace(microsecond=0)

        state = self.store.get_state(conversation_id)
        if state.get("pending"):
            if _YES.match(text):
                self.store.add_message(conversation_id, "user", text)
                return self.confirm_pending(conversation_id, now=now, record_user_message=False)
            if _NO.match(text):
                self.store.add_message(conversation_id, "user", text)
                return self.cancel_pending(conversation_id, record_user_message=False)
            state.pop("pending", None)  # the user moved on; the old action is dropped
            self.store.set_state(conversation_id, state)

        history = self.store.history_for_llm(conversation_id, self.settings.history_messages)
        self.store.add_message(conversation_id, "user", text)
        try:
            result = self._run(conversation_id, text, history, state, now)
        except AssistantError as exc:
            result = AgentResult(str(exc), kind="error", module=state.get("last_module", "general"))
        except Exception as exc:  # never crash the app; the details go to the log
            log.exception("The agent failed")
            result = AgentResult(
                f"Something went wrong ({type(exc).__name__}: {exc}). Details are in logs/assistant.log.",
                kind="error",
            )
        self.store.add_message(conversation_id, "assistant", result.reply, meta=result.meta())
        return result

    def confirm_pending(
        self, conversation_id: int, now: datetime | None = None, record_user_message: bool = True
    ) -> AgentResult:
        """Run the actions the user just approved."""
        now = (now or datetime.now()).replace(microsecond=0)
        if record_user_message:
            self.store.add_message(conversation_id, "user", "Yes, go ahead.")
        state = self.store.get_state(conversation_id)
        pending = state.pop("pending", None)
        self.store.set_state(conversation_id, state)

        if not pending:
            result = AgentResult("There is nothing waiting for confirmation.", kind="error")
        else:
            ctx = ToolContext(self.services, conversation_id, "", state, now)
            outputs: list[str] = []
            used: list[str] = []
            for call in pending.get("calls", []):
                tool = TOOLS.get(str(call.get("tool")))
                if tool is None:
                    outputs.append(f"Skipped an unknown action ({call.get('tool')}).")
                    continue
                try:
                    args = tool.parse_args(call.get("arguments") or {})
                except ValidationError as exc:
                    outputs.append(f"Skipped {tool.name}: {_short_validation(exc)}")
                    continue
                outputs.append(self._run_tool(_Planned(tool, args), ctx))
                used.append(tool.name)
            self.store.set_state(conversation_id, ctx.state)
            result = AgentResult("\n\n".join(outputs) or "Done.", module=state.get("last_module", "general"),
                                 tools_used=used)
        self.store.add_message(conversation_id, "assistant", result.reply, meta=result.meta())
        return result

    def cancel_pending(self, conversation_id: int, record_user_message: bool = True) -> AgentResult:
        """Drop the action waiting for confirmation, without running it."""
        if record_user_message:
            self.store.add_message(conversation_id, "user", "No, cancel that.")
        state = self.store.get_state(conversation_id)
        had_pending = state.pop("pending", None) is not None
        self.store.set_state(conversation_id, state)
        reply = "Cancelled. Nothing was changed." if had_pending else "There was nothing to cancel."
        result = AgentResult(reply, module=state.get("last_module", "general"))
        self.store.add_message(conversation_id, "assistant", result.reply, meta=result.meta())
        return result

    # ------------------------------------------------------------------ the loop

    def _run(
        self, conversation_id: int, text: str, history: list[dict[str, str]], state: dict[str, Any], now: datetime
    ) -> AgentResult:
        """Steps 2-7 of the list at the top of this file: route, ask the model, check, run or confirm."""
        module, how = self.router.route(text, history, state.get("last_module"))
        log.info("Message routed to %s (%s)", module, how)
        state["last_module"] = module
        ctx = ToolContext(self.services, conversation_id, text, state, now)
        try:
            tools = tools_for_module(module)
            specs = [tool.spec() for tool in tools] or None
            system = prompts.AGENT_BASE.format(now=now.strftime("%A, %d %B %Y, %H:%M"))
            system += "\n\n" + prompts.MODULE_GUIDES[module]
            messages: list[dict[str, Any]] = [{"role": "system", "content": system}, *history,
                                              {"role": "user", "content": text}]

            for _round in range(max(1, self.settings.max_tool_rounds)):
                reply = self.services.llm.chat(messages, tools=specs)
                if not reply.tool_calls:
                    answer = reply.content or "I'm not sure how to help with that. Could you say it another way?"
                    return AgentResult(answer, module=module)

                planned, problems = self._plan(reply.tool_calls)
                if planned:
                    for problem in problems:
                        log.info("Ignored a bad tool call next to good ones: %s", problem.message)
                    return self._execute(planned, ctx, module)

                # Every call was wrong: explain why and let the model try again.
                log.info("Tool call problems: %s", [p.message for p in problems])
                messages.append({
                    "role": "assistant",
                    "content": reply.content or "",
                    "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in reply.tool_calls],
                })
                for problem in problems:
                    messages.append({"role": "tool", "tool_name": problem.name, "content": problem.message})

            return AgentResult(
                "Sorry, I couldn't work out how to do that. Try saying it differently, "
                "or use the Documents, Tasks or Emails page.",
                kind="error",
                module=module,
            )
        finally:
            self.store.set_state(conversation_id, ctx.state)

    def _plan(self, calls: list[ToolCall]) -> tuple[list[_Planned], list[_Problem]]:
        """Check each requested call: does the tool exist, are the arguments valid?"""
        planned: list[_Planned] = []
        problems: list[_Problem] = []
        for call in calls[:_MAX_CALLS_PER_REPLY]:
            tool = TOOLS.get(call.name)
            if tool is None:
                problems.append(_Problem(call.name, f"There is no tool named '{call.name}'. "
                                                    f"Available tools: {', '.join(TOOLS)}."))
                continue
            try:
                args = tool.parse_args(call.arguments)
            except ValidationError as exc:
                problems.append(_Problem(call.name, f"Invalid arguments for {call.name}: {_short_validation(exc)}. "
                                                    "Call it again with correct arguments."))
                continue
            planned.append(_Planned(tool, args))
        return planned, problems

    def _execute(self, planned: list[_Planned], ctx: ToolContext, module: str) -> AgentResult:
        """Run safe calls now; turn risky ones into a confirmation request."""
        writes = [p for p in planned if p.tool.risk == "write"]
        bulk = len(writes) > 1
        risky = [p for p in planned if p.tool.risk == "confirm" or (bulk and p.tool.risk == "write")]
        risky_ids = {id(p) for p in risky}
        safe = [p for p in planned if id(p) not in risky_ids]

        outputs: list[str] = []
        used: list[str] = []
        for item in safe:
            outputs.append(self._run_tool(item, ctx))
            used.append(item.tool.name)

        if risky:
            previews: list[str] = []
            calls: list[dict[str, Any]] = []
            for item in risky:
                prepared = self._prepare(item, ctx)
                if prepared.ok:
                    previews.append(prepared.message)
                    calls.append({"tool": item.tool.name, "arguments": prepared.arguments})
                else:
                    outputs.append(prepared.message)
            if calls:
                ctx.state["pending"] = {"calls": calls, "preview": previews, "created_at": ctx.now.isoformat()}
                outputs.append(
                    "**Please confirm:**\n"
                    + "\n".join(f"- {line}" for line in previews)
                    + "\n\nReply **yes** to go ahead or **no** to cancel."
                )
                return AgentResult("\n\n".join(outputs), kind="confirm", module=module,
                                   tools_used=used + [c["tool"] for c in calls])

        return AgentResult("\n\n".join(outputs) or "Done.", module=module, tools_used=used)

    def _prepare(self, item: _Planned, ctx: ToolContext) -> Prepared:
        """Build the confirmation text for a risky call (or the reason it cannot run)."""
        if item.tool.prepare is None:
            return Prepared(True, f"Run **{item.tool.name}** with {describe_arguments(item.args)}",
                            item.args.model_dump(mode="json"))
        try:
            return item.tool.prepare(item.args, ctx)
        except AssistantError as exc:
            return Prepared(False, str(exc))

    def _run_tool(self, item: _Planned, ctx: ToolContext) -> str:
        """Run one tool, catch its errors, and log it."""
        started = time.perf_counter()
        ok = True
        try:
            result = item.tool.run(item.args, ctx)
        except AssistantError as exc:
            ok = False
            result = str(exc)
        except Exception as exc:
            ok = False
            log.exception("Tool %s failed", item.tool.name)
            result = f"The {item.tool.name} action failed ({type(exc).__name__}: {exc})."
        duration_ms = int((time.perf_counter() - started) * 1000)
        log.info("Tool %s finished in %d ms (ok=%s)", item.tool.name, duration_ms, ok)
        self.store.log_tool_call(
            ctx.conversation_id, item.tool.name, item.args.model_dump(mode="json"), result, ok, duration_ms
        )
        return result
