"""BoardroomOrchestrator — drives the 4-phase deliberation.

Flow:
  framing → perspectives → options → synthesis(JSON)

Each phase is one LLM call whose output feeds the next, using prompts from
PromptBuilder and the OpenAI-compatible LLMClient. The final phase asks for a
strict JSON object which we parse into the contract the Odysseus frontend
expects:

    { summary, decision_options[{title, description}], action_plan[...], minutes }

Resilience: if the LLM is not configured, or any phase errors, we fall back to a
deterministic, clearly-labelled synthesis so the service still returns a usable
session rather than failing the request. The fallback is marked via
`result["llm_used"] = False` so callers can tell real deliberation from stub.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from .client import LLMClient, LLMError
from .prompt_templates import BOARD_SEATS, PromptBuilder

logger = logging.getLogger("boardroom.orchestrator")


class BoardroomOrchestrator:
    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        prompt_builder: Optional[PromptBuilder] = None,
    ) -> None:
        self.llm = llm or LLMClient()
        self.prompts = prompt_builder or PromptBuilder()

    async def run(self, idea: str, context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Run the full deliberation and return the structured session result."""
        idea = (idea or "").strip()
        context = context if isinstance(context, dict) else {}

        if not self.llm.is_configured:
            logger.info("LLM not configured — returning deterministic fallback synthesis.")
            return self._fallback(idea, context, reason="LLM endpoint not configured")

        system = self.prompts.system_persona()
        try:
            framing = await self.llm.complete(
                system, self.prompts.framing_prompt(idea, context)
            )
            perspectives = await self.llm.complete(
                system, self.prompts.perspectives_prompt(idea, context, framing)
            )
            options = await self.llm.complete(
                system, self.prompts.options_prompt(idea, context, framing, perspectives)
            )
            synthesis_raw = await self.llm.complete(
                system,
                self.prompts.synthesis_prompt(idea, context, framing, perspectives, options),
                temperature=0.2,
            )
        except LLMError as exc:
            logger.warning("LLM phase failed (%s) — falling back.", exc)
            return self._fallback(idea, context, reason=f"LLM call failed: {exc}")

        result = self._parse_synthesis(synthesis_raw)
        # Always attach the full transcript as minutes-of-record if the model
        # didn't produce usable minutes, and keep the phase trail for debugging.
        if not result.get("minutes"):
            result["minutes"] = self._assemble_minutes(framing, perspectives, options)
        result.setdefault("summary", "")
        result.setdefault("decision_options", [])
        result.setdefault("action_plan", [])
        result["idea"] = idea
        result["llm_used"] = True
        result["phases"] = {
            "framing": framing,
            "perspectives": perspectives,
            "options": options,
        }
        return result

    # ------------------------------------------------------------------ #
    # Synthesis parsing
    # ------------------------------------------------------------------ #
    def _parse_synthesis(self, raw: str) -> Dict[str, Any]:
        """Best-effort extraction of the JSON synthesis from the model output."""
        payload = _extract_json_object(raw)
        if payload is None:
            logger.warning("Synthesis was not valid JSON; wrapping raw text as summary.")
            return {
                "summary": raw.strip()[:2000],
                "decision_options": [],
                "action_plan": [],
                "minutes": raw.strip(),
            }

        return {
            "summary": _as_text(payload.get("summary")),
            "decision_options": _normalize_options(payload.get("decision_options")),
            "action_plan": _normalize_action_plan(payload.get("action_plan")),
            "minutes": _as_text(payload.get("minutes")),
        }

    @staticmethod
    def _assemble_minutes(framing: str, perspectives: str, options: str) -> str:
        return (
            "## Framing\n"
            f"{framing.strip()}\n\n"
            "## Board Perspectives\n"
            f"{perspectives.strip()}\n\n"
            "## Decision Options\n"
            f"{options.strip()}"
        )

    # ------------------------------------------------------------------ #
    # Deterministic fallback (no/failed LLM)
    # ------------------------------------------------------------------ #
    def _fallback(self, idea: str, context: Dict[str, Any], *, reason: str) -> Dict[str, Any]:
        idea_display = idea or "(no proposal provided)"
        constraints = _context_highlights(context)

        options = [
            {
                "title": "Proceed now",
                "description": (
                    "Commit to the proposal as stated and begin execution immediately. "
                    "Upside: fastest path to value. Risk: limited validation before spend."
                ),
            },
            {
                "title": "Pilot first",
                "description": (
                    "Run a time-boxed pilot to validate the riskiest assumptions before "
                    "full commitment. Upside: de-risks the decision. Risk: slower start."
                ),
            },
            {
                "title": "Defer / re-scope",
                "description": (
                    "Hold and tighten scope or gather missing context first. "
                    "Upside: avoids premature commitment. Risk: opportunity cost."
                ),
            },
        ]

        action_plan = [
            "Confirm the single primary objective and the hard constraints.",
            "Identify the top 2-3 unknowns that would change the decision.",
            "Assign an owner and a decision date for each open question.",
            "Configure an LLM endpoint (BOARDROOM_LLM_BASE_URL) to enable full "
            "multi-agent deliberation, then re-convene.",
        ]

        minutes = (
            "## Boardroom Minutes (offline synthesis)\n\n"
            f"_Generated without a live LLM ({reason}). This is a structured stub so the "
            "workflow is usable end-to-end; configure an LLM endpoint for real "
            "deliberation._\n\n"
            f"**Proposal:** {idea_display}\n\n"
            f"**Context highlights:**\n{constraints}\n\n"
            "**Seats consulted:** "
            + ", ".join(seat["role"] for seat in BOARD_SEATS)
            + "\n\n"
            "**Recommendation:** Validate the riskiest assumption with a small pilot "
            "before full commitment, unless time-to-market is the dominant constraint."
        )

        return {
            "idea": idea,
            "summary": (
                "Offline synthesis: the board recommends de-risking the proposal with a "
                "short pilot before full commitment. Configure an LLM endpoint to run the "
                "full multi-agent deliberation."
            ),
            "decision_options": options,
            "action_plan": action_plan,
            "minutes": minutes,
            "llm_used": False,
            "fallback_reason": reason,
        }


# ---------------------------------------------------------------------- #
# Parsing helpers
# ---------------------------------------------------------------------- #
def _extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    """Pull the first balanced JSON object out of an LLM response."""
    if not raw:
        return None
    text = raw.strip()

    # Strip ```json ... ``` fences if present.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)

    # Fast path: the whole thing is JSON.
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass

    # Fallback: find the first balanced {...} span and try to parse it.
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    parsed = json.loads(candidate)
                    return parsed if isinstance(parsed, dict) else None
                except ValueError:
                    return None
    return None


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, dict)):
        try:
            return json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _normalize_options(value: Any) -> List[Dict[str, str]]:
    if not isinstance(value, list):
        return []
    out: List[Dict[str, str]] = []
    for i, item in enumerate(value):
        if isinstance(item, dict):
            title = _as_text(item.get("title") or item.get("name") or f"Option {i + 1}")
            description = _as_text(item.get("description") or item.get("detail") or "")
            out.append({"title": title, "description": description})
        elif isinstance(item, str):
            out.append({"title": f"Option {i + 1}", "description": item.strip()})
    return out


def _normalize_action_plan(value: Any) -> List[str]:
    if isinstance(value, list):
        return [_as_text(v) for v in value if _as_text(v)]
    if isinstance(value, str):
        return [line.strip() for line in re.split(r"\n+", value) if line.strip()]
    return []


def _context_highlights(context: Dict[str, Any]) -> str:
    if not context:
        return "- (none provided)"
    lines: List[str] = []
    for key, val in context.items():
        rendered = json.dumps(val, ensure_ascii=False) if isinstance(val, (dict, list)) else str(val)
        if len(rendered) > 200:
            rendered = rendered[:197] + "..."
        lines.append(f"- **{key}**: {rendered}")
    return "\n".join(lines)
