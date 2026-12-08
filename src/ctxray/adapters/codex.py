"""Codex CLI session adapter.

Parses ``rollout-*.jsonl`` files stored under ``~/.codex/sessions/``.
Each JSONL line has a ``type`` + ``payload`` structure with event types:
``session_meta``, ``event_msg`` (user_message, agent_message, error,
token_count, exec_command_end), and ``response_item`` (local_shell_call,
function_call).

Newer Codex releases no longer write ``event_msg``/``user_message`` or
``agent_message``. User and assistant text arrives only as
``response_item``/``message`` items with ``role`` and a ``content`` list,
and tools also appear as ``custom_tool_call``. User messages in that format
mix the typed prompt with injected context blocks (``<environment_context>``,
AGENTS.md instructions, heartbeats, hook prompts), which are stripped.
A file is read in the old style when it contains any ``user_message`` event,
so a prompt is never counted twice.

Ref: https://github.com/openai/codex
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from ctxray.adapters.base import BaseAdapter
from ctxray.adapters.filters import should_keep_prompt
from ctxray.core.models import Prompt

if TYPE_CHECKING:
    from ctxray.core.conversation import ConversationTurn

_DEFAULT_CODEX_HOME = "~/.codex"

_INJECTED_PREFIXES = (
    "<",  # <environment_context>, <heartbeat>, <hook_prompt ...>, <in-app-browser-context> ...
    "# AGENTS.md instructions",
    "# Files mentioned by the user",
)
_REQUEST_MARKER = "## My request for Codex:"


def _content_text(content: object, part_types: tuple[str, ...]) -> list[str]:
    """Return the text of content parts whose type is in ``part_types``."""
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        return []
    texts: list[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in part_types:
            text = part.get("text")
            if isinstance(text, str):
                texts.append(text)
    return texts


def extract_user_text(payload: dict) -> str:
    """Return only the text the person typed in a new-format user message."""
    kept: list[str] = []
    for text in _content_text(payload.get("content"), ("input_text", "text")):
        if _REQUEST_MARKER in text:
            text = text.split(_REQUEST_MARKER, 1)[1]
        stripped = text.strip()
        if not stripped or stripped.startswith(_INJECTED_PREFIXES):
            continue
        kept.append(stripped)
    return "\n\n".join(kept)


def extract_assistant_text(payload: dict) -> str:
    """Return the visible text of a new-format assistant message."""
    texts = _content_text(payload.get("content"), ("output_text", "text"))
    return " ".join(t.strip() for t in texts if t.strip())


def _is_new_user_message(line_type: str, payload: dict) -> bool:
    return (
        line_type == "response_item"
        and payload.get("type") == "message"
        and payload.get("role") == "user"
    )


def _is_new_assistant_message(line_type: str, payload: dict) -> bool:
    return (
        line_type == "response_item"
        and payload.get("type") == "message"
        and payload.get("role") == "assistant"
    )


class CodexAdapter(BaseAdapter):
    """Adapter for OpenAI Codex CLI session files."""

    name = "codex"
    default_session_path = _DEFAULT_CODEX_HOME

    def __init__(self, codex_home: Path | None = None) -> None:
        self._home = codex_home or Path(os.path.expanduser(_DEFAULT_CODEX_HOME))

    def detect_installed(self) -> bool:
        return len(self.discover_sessions()) > 0

    def discover_sessions(self) -> list[Path]:
        """Find all rollout-*.jsonl files under ~/.codex/sessions/."""
        sessions_dir = self._home / "sessions"
        if not sessions_dir.is_dir():
            return []
        return sorted(sessions_dir.rglob("rollout-*.jsonl"))

    def parse_session(self, path: Path) -> list[Prompt]:
        """Parse a Codex CLI rollout JSONL file into Prompt objects."""
        prompts: list[Prompt] = []
        session_id = self._session_id_from_path(path)
        project = ""
        if self._is_machine_session(path):
            return []
        legacy = self._has_legacy_user_events(path)

        for line_data in self._iter_lines(path):
            # Extract project from session_meta
            if line_data.get("type") == "session_meta":
                payload = line_data.get("payload", {})
                project = payload.get("cwd", "")
                if project:
                    project = project.rsplit("/", 1)[-1]
                continue

            payload = line_data.get("payload", {})
            if not isinstance(payload, dict):
                continue
            payload_type = payload.get("type", "")

            if legacy and payload_type == "user_message":
                text = (payload.get("message") or "").strip()
            elif not legacy and _is_new_user_message(line_data.get("type", ""), payload):
                text = extract_user_text(payload)
            else:
                continue
            if not should_keep_prompt(text):
                continue
            prompts.append(
                Prompt(
                    text=text,
                    source=self.name,
                    session_id=session_id,
                    project=project,
                    timestamp=line_data.get("timestamp", ""),
                )
            )

        return prompts

    def parse_conversation(self, path: Path) -> list[ConversationTurn]:
        """Parse full conversation including assistant turns and tool calls."""
        from ctxray.core.conversation import ConversationTurn

        turns: list[ConversationTurn] = []
        turn_index = 0
        if self._is_machine_session(path):
            return []
        legacy = self._has_legacy_user_events(path)

        # Accumulator for the current assistant turn
        asst_text = ""
        asst_tool_names: list[str] = []
        asst_tool_paths: list[str] = []
        asst_has_error = False
        asst_error_text = ""
        asst_timestamp = ""
        in_assistant_turn = False

        def _flush_assistant() -> None:
            nonlocal turn_index, in_assistant_turn
            nonlocal asst_text, asst_tool_names, asst_tool_paths
            nonlocal asst_has_error, asst_error_text, asst_timestamp

            if not in_assistant_turn:
                return
            if not asst_text and not asst_tool_names:
                in_assistant_turn = False
                return

            turns.append(
                ConversationTurn(
                    role="assistant",
                    text=asst_text.strip(),
                    timestamp=asst_timestamp,
                    turn_index=turn_index,
                    tool_calls=len(asst_tool_names),
                    has_error=asst_has_error,
                    tool_use_paths=asst_tool_paths[:],
                    tool_names=asst_tool_names[:],
                    error_text=asst_error_text,
                )
            )
            turn_index += 1

            # Reset
            asst_text = ""
            asst_tool_names = []
            asst_tool_paths = []
            asst_has_error = False
            asst_error_text = ""
            asst_timestamp = ""
            in_assistant_turn = False

        for line_data in self._iter_lines(path):
            line_type = line_data.get("type", "")
            payload = line_data.get("payload", {})
            payload_type = payload.get("type", "") if isinstance(payload, dict) else ""
            timestamp = line_data.get("timestamp", "")

            # User message → flush assistant, emit user turn
            is_user = (legacy and payload_type == "user_message") or (
                not legacy
                and isinstance(payload, dict)
                and _is_new_user_message(line_type, payload)
            )
            if is_user:
                text = (
                    (payload.get("message") or "").strip()
                    if payload_type == "user_message"
                    else extract_user_text(payload)
                )
                _flush_assistant()
                if not should_keep_prompt(text):
                    continue
                turns.append(
                    ConversationTurn(
                        role="user",
                        text=text,
                        timestamp=timestamp,
                        turn_index=turn_index,
                    )
                )
                turn_index += 1
                continue

            # Agent message → start or continue assistant turn
            is_asst = (legacy and payload_type == "agent_message" and line_type == "event_msg") or (
                not legacy
                and isinstance(payload, dict)
                and _is_new_assistant_message(line_type, payload)
            )
            if is_asst:
                if not in_assistant_turn:
                    in_assistant_turn = True
                    asst_timestamp = timestamp
                msg = (
                    payload.get("message") or ""
                    if payload_type == "agent_message"
                    else extract_assistant_text(payload)
                )
                if msg:
                    asst_text += (" " + msg) if asst_text else msg
                continue

            # Tool call: local_shell_call
            if line_type == "response_item" and payload_type == "local_shell_call":
                if not in_assistant_turn:
                    in_assistant_turn = True
                    asst_timestamp = timestamp
                action = payload.get("action", {})
                cmd = action.get("command", [])
                tool_name = cmd[0] if cmd else "shell"
                asst_tool_names.append(tool_name)
                continue

            # Tool call: function_call (and custom_tool_call in newer releases)
            if line_type == "response_item" and payload_type in (
                "function_call",
                "custom_tool_call",
            ):
                if not in_assistant_turn:
                    in_assistant_turn = True
                    asst_timestamp = timestamp
                name = payload.get("name", "function")
                asst_tool_names.append(name)
                continue

            # Command execution result
            if payload_type == "exec_command_end":
                exit_code = payload.get("exit_code", 0)
                if exit_code != 0:
                    asst_has_error = True
                    output = payload.get("aggregated_output", "")
                    if output and not asst_error_text:
                        asst_error_text = output[:200]
                # Track file paths from commands
                cmd = payload.get("command", [])
                for arg in cmd[1:]:
                    if "/" in arg or "." in arg:
                        asst_tool_paths.append(arg)
                        break
                continue

            # Error event
            if payload_type == "error":
                asst_has_error = True
                msg = payload.get("message", "")
                if msg and not asst_error_text:
                    asst_error_text = msg[:200]
                continue

        # Flush final assistant turn
        _flush_assistant()

        return turns

    def _session_id_from_path(self, path: Path) -> str:
        """Extract session ID from rollout filename.

        rollout-2025-05-07T17-24-21-UUID.jsonl → UUID part
        """
        stem = path.stem  # rollout-2025-05-07T17-24-21-UUID
        # Remove 'rollout-' prefix
        rest = stem[len("rollout-") :] if stem.startswith("rollout-") else stem
        # The UUID is the last 36 chars (8-4-4-4-12 format)
        if len(rest) > 36:
            return rest[-36:]
        return rest

    _MACHINE_THREAD_SOURCES = ("guardian_review", "subagent", "automation")

    @classmethod
    def _is_machine_session(cls, path: Path) -> bool:
        """Return True for sessions no person typed into.

        Codex Desktop labels each rollout in its ``session_meta`` line.
        ``guardian_review`` sessions are the auto-approval checker,
        ``subagent`` sessions get their prompt from a parent agent, and
        ``automation`` sessions replay a saved scheduled prompt.
        """
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    if entry.get("type") != "session_meta":
                        return False
                    payload = entry.get("payload") or {}
                    if payload.get("thread_source") in cls._MACHINE_THREAD_SOURCES:
                        return True
                    source = payload.get("source")
                    return isinstance(source, dict) and "subagent" in source
        except (OSError, json.JSONDecodeError):
            return False
        return False

    @classmethod
    def _has_legacy_user_events(cls, path: Path) -> bool:
        """True when the file uses the older event_msg/user_message records."""
        for line_data in cls._iter_lines(path):
            payload = line_data.get("payload")
            if (
                line_data.get("type") == "event_msg"
                and isinstance(payload, dict)
                and payload.get("type") == "user_message"
            ):
                return True
        return False

    @staticmethod
    def _iter_lines(path: Path):
        """Yield parsed JSON objects from a JSONL file, skipping bad lines."""
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
