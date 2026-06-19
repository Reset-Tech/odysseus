"""PromptBuilder — assembles the prompts for each boardroom phase.

The boardroom runs a 4-phase deliberation:
  1. framing      — restate the problem, surface objectives & constraints
  2. perspectives — each board member argues from their seat
  3. options      — converge on distinct decision options with trade-offs
  4. synthesis    — final structured verdict (summary / decisions / actions / minutes)

Every method returns plain strings; the orchestrator pairs them with the system
persona and feeds them to the LLM client. Keeping prompt text isolated here means
the orchestration logic stays about *flow*, not wording.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

# The standing board. Each seat gets a distinct lens so the deliberation
# surfaces genuine trade-offs rather than one homogeneous voice.
BOARD_SEATS: List[Dict[str, str]] = [
    {"role": "Chair (Senthora, COO)", "icon": "👑", "lens": "execution, orchestration, and getting the whole ecosystem to actually run"},
    {"role": "CEO", "icon": "🧭", "lens": "vision, market positioning, and long-term strategy"},
    {"role": "CFO", "icon": "💰", "lens": "cost, runway, ROI, and financial risk"},
    {"role": "CTO", "icon": "🛠️", "lens": "technical feasibility, architecture, and delivery risk"},
    {"role": "Head of Product", "icon": "🎯", "lens": "user value, scope, and what to build first"},
    {"role": "Risk & Compliance", "icon": "🛡️", "lens": "security, legal, operational and reputational risk"},
]


class PromptBuilder:
    """Builds the system persona and the per-phase user prompts."""

    def __init__(self, seats: List[Dict[str, str]] | None = None) -> None:
        self.seats = seats or BOARD_SEATS

    # ----- system persona -------------------------------------------------
    def system_persona(self) -> str:
        return (
            "You are the Senthora Boardroom: a council of senior executives that "
            "turns a proposal into a clear decision, concrete options, and an "
            "actionable plan. You are rigorous, concise, and commercially minded. "
            "You never invent facts that contradict the provided context. When the "
            "context is thin you state your assumptions explicitly. You write for "
            "operators who need to act, not for an audience that wants prose."
        )

    # ----- shared helpers -------------------------------------------------
    def _context_block(self, context: Dict[str, Any] | None) -> str:
        if not context:
            return "No additional context was supplied."
        try:
            return json.dumps(context, indent=2, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(context)

    def _seats_block(self) -> str:
        return "\n".join(
            f"- {seat['role']}: focuses on {seat['lens']}" for seat in self.seats
        )

    # ----- phase 1: framing ----------------------------------------------
    def framing_prompt(self, idea: str, context: Dict[str, Any] | None) -> str:
        return (
            "PHASE 1 — FRAMING.\n"
            "A board member has put the following proposal to the table:\n\n"
            f"PROPOSAL:\n{idea}\n\n"
            f"CONTEXT (JSON):\n{self._context_block(context)}\n\n"
            "Restate the core decision in one sentence. Then list, as short bullets:\n"
            "- the primary objective(s)\n"
            "- the hard constraints (budget, timeline, tech, people)\n"
            "- the key unknowns / assumptions\n"
            "Keep it tight — this framing seeds the rest of the meeting."
        )

    # ----- phase 2: perspectives -----------------------------------------
    def perspectives_prompt(
        self, idea: str, context: Dict[str, Any] | None, framing: str
    ) -> str:
        return (
            "PHASE 2 — PERSPECTIVES.\n"
            "The board has framed the decision as follows:\n\n"
            f"{framing}\n\n"
            "Now give each seat's position. For every seat below, write 2-4 sentences "
            "from that seat's point of view — their recommendation, their main concern, "
            "and any condition they'd attach to a 'yes'.\n\n"
            f"SEATS:\n{self._seats_block()}\n\n"
            f"(Original proposal, for reference: {idea})\n\n"
            "Format each as:  **<Role>:** <their position>"
        )

    # ----- phase 3: options ----------------------------------------------
    def options_prompt(
        self,
        idea: str,
        context: Dict[str, Any] | None,
        framing: str,
        perspectives: str,
    ) -> str:
        return (
            "PHASE 3 — OPTIONS.\n"
            "Given the framing and the board's perspectives below, converge on 2-4 "
            "DISTINCT decision options. They must be genuinely different paths, not "
            "variations of one. For each option give a short title and 1-3 sentences "
            "covering what it is, its main upside, and its main risk.\n\n"
            f"FRAMING:\n{framing}\n\n"
            f"PERSPECTIVES:\n{perspectives}\n\n"
            "Format each option as:  **<Title>:** <description incl. upside and risk>"
        )

    # ----- phase 4: synthesis (structured) -------------------------------
    def synthesis_prompt(
        self,
        idea: str,
        context: Dict[str, Any] | None,
        framing: str,
        perspectives: str,
        options: str,
    ) -> str:
        schema_hint = (
            "{\n"
            '  "summary": "2-4 sentence executive summary of the board\'s recommendation",\n'
            '  "decision_options": [\n'
            '    {"title": "short title", "description": "what it is + key trade-off"}\n'
            "  ],\n"
            '  "action_plan": ["concrete next step", "concrete next step"],\n'
            '  "minutes": "concise minutes of the meeting as readable text"\n'
            "}"
        )
        return (
            "PHASE 4 — SYNTHESIS.\n"
            "Produce the board's final, structured output. Respond with ONLY a single "
            "valid JSON object (no markdown fences, no commentary) matching exactly "
            "this shape:\n\n"
            f"{schema_hint}\n\n"
            "Rules:\n"
            "- `summary`: the board's recommended direction and why.\n"
            "- `decision_options`: carry forward the options from phase 3 (2-4 items).\n"
            "- `action_plan`: 3-7 concrete, ordered next steps an operator can execute.\n"
            "- `minutes`: a readable digest of framing → perspectives → decision.\n\n"
            f"ORIGINAL PROPOSAL:\n{idea}\n\n"
            f"FRAMING:\n{framing}\n\n"
            f"PERSPECTIVES:\n{perspectives}\n\n"
            f"OPTIONS:\n{options}\n\n"
            "Return the JSON object now."
        )
