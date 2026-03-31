"""
context_manager.py  (v4 — goal tracking & action history)
==========================================================
Provides stateful context across multiple "Continue" presses
so the agent remembers what it's doing and doesn't repeat actions.

Features
--------
* User-settable goal (what you're trying to accomplish)
* Action history with timestamps (last N actions)
* Prompt section generators for the logic model
* Clear/reset functionality
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

from config import settings

logger = logging.getLogger(__name__)

CTX_CFG = settings.context


@dataclass
class ActionRecord:
    """One record in the action history."""
    timestamp: str
    action: str
    target: str
    text: str
    reasoning: str
    result: str

    def to_prompt_line(self) -> str:
        """Format this record for inclusion in a prompt."""
        parts = [f"[{self.timestamp}] action={self.action}"]
        if self.target:
            parts.append(f"target={self.target}")
        if self.text:
            parts.append(f"text={repr(self.text[:80])}")
        parts.append(f"→ {self.result}")
        return " | ".join(parts)


class ContextManager:
    """
    Tracks the user's goal and history of recent actions.

    Used by the logic agent to:
    - Know what the user is trying to accomplish
    - Avoid repeating the same action
    - Understand the sequence of steps taken so far
    """

    def __init__(self) -> None:
        self._goal: str = CTX_CFG.default_goal
        self._history: List[ActionRecord] = []
        self._max_history: int = CTX_CFG.max_history

    # ── Goal management ───────────────────────────────────────

    @property
    def goal(self) -> str:
        return self._goal

    @goal.setter
    def goal(self, value: str) -> None:
        self._goal = value.strip()
        if self._goal:
            logger.info("Goal set: %s", self._goal)
        else:
            logger.info("Goal cleared.")

    def has_goal(self) -> bool:
        return bool(self._goal)

    # ── History management ────────────────────────────────────

    @property
    def history(self) -> List[ActionRecord]:
        return list(self._history)

    @property
    def action_count(self) -> int:
        return len(self._history)

    def record_action(
        self,
        action: str,
        target: str = "",
        text: str = "",
        reasoning: str = "",
        result: str = "",
    ) -> None:
        """Record a completed action."""
        record = ActionRecord(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            action=action,
            target=target,
            text=text,
            reasoning=reasoning,
            result=result,
        )
        self._history.append(record)

        # Trim to max
        while len(self._history) > self._max_history:
            self._history.pop(0)

        logger.debug(
            "Action recorded: %s (history: %d/%d)",
            record.to_prompt_line(),
            len(self._history),
            self._max_history,
        )

    def clear_history(self) -> None:
        """Clear all action history."""
        self._history.clear()
        logger.info("Action history cleared.")

    def reset(self) -> None:
        """Clear goal and history."""
        self._goal = ""
        self._history.clear()
        logger.info("Context fully reset.")

    # ── Prompt generation ─────────────────────────────────────

    def get_goal_section(self) -> str:
        """
        Return a formatted goal section for the logic prompt.
        Returns empty string if no goal is set.
        """
        if not self._goal:
            return ""
        return (
            f"=== USER'S GOAL ===\n"
            f"{self._goal}\n"
            f"=== END GOAL ===\n\n"
        )

    def get_history_section(self) -> str:
        """
        Return a formatted history section for the logic prompt.
        Returns empty string if history is empty or disabled.
        """
        if not CTX_CFG.include_history_in_prompt:
            return ""
        if not self._history:
            return ""

        lines = [r.to_prompt_line() for r in self._history[-5:]]  # last 5 only
        return (
            f"=== RECENT ACTIONS (do NOT repeat these) ===\n"
            + "\n".join(lines) + "\n"
            f"=== END HISTORY ===\n\n"
        )

    def get_summary(self) -> str:
        """Human-readable summary for the GUI."""
        parts = []
        if self._goal:
            parts.append(f"🎯 Goal: {self._goal}")
        parts.append(f"📋 Actions taken: {len(self._history)}")
        if self._history:
            last = self._history[-1]
            parts.append(f"⏮  Last: {last.action} → {last.result[:50]}")
        return "\n".join(parts) if parts else "No context set."
