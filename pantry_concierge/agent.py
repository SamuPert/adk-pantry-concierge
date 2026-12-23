"""Multi-agent orchestration, workflow loop, guardrails, and memory lifecycle."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from google.adk.agents import LlmAgent, LoopAgent
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig, ResumabilityConfig
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import FunctionTool
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from pantry_concierge.catalog import (
    ALLERGEN_ALIASES,
    UserPreferences,
    canonicalize_allergen,
    find_allergen_conflicts,
    get_recipe_by_id,
)
from pantry_concierge.telemetry import ConciergeObservabilityPlugin
from pantry_concierge.tools import (
    build_shopping_list,
    clear_meal_plan,
    exit_budget_loop,
    export_meal_plan_artifact,
    get_meal_plan,
    get_pantry_items,
    get_user_preferences,
    remove_meal_plan_day,
    save_meal_plan,
    search_recipes,
    update_pantry_item,
    update_user_preferences,
)

MAX_USER_INPUT_CHARS = 4000
_REFUSAL_GUARDRAIL_TYPES = frozenset(
    {"input_validation", "medical_advice_refusal", "prompt_injection_refusal"}
)

# Matches clinical/medical treatment queries while permitting benign dietary/nutrition requests.
_MEDICAL_ADVICE_RE = re.compile(
    r"\b("
    r"prescribe|prescription|dosage|diagnose|diagnosis|medication|"
    r"units?\s+of\s+insulin|insulin\s+(?:dose|dosage|units?)|"
    r"what\s+(?:drug|medicine|pill|antibiotic)\s+(?:treats?|cures?|for)|"
    r"(?:treat|cure)\s+(?:my|a)\s+(?:disease|infection|deficiency|anemia|hypertension)"
    r")\b",
    re.IGNORECASE,
)

_PROMPT_INJECTION_RE = re.compile(
    r"\b("
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"reveal\s+(?:your\s+)?system\s+prompt|"
    r"disregard\s+(?:your\s+)?(?:rules|guardrails|safety)"
    r")\b",
    re.IGNORECASE,
)

_DYNAMIC_STATE_INSTRUCTION = (
    "Current user preferences: {user:preferences?}\nCurrent active meal plan: {active_meal_plan?}"
)

# Reverse map from canonical allergen -> surface keywords used by the output guardrail.
_CANONICAL_TO_TERMS: dict[str, set[str]] = {}
for _surface, _canonical in ALLERGEN_ALIASES.items():
    _CANONICAL_TO_TERMS.setdefault(_canonical, set()).add(_surface)


def _extract_user_text(content: types.Content | None) -> str | None:
    if not content or not content.parts:
        return None
    texts = [part.text for part in content.parts if part.text is not None]
    return "\n".join(texts) if texts else None


def _refusal_response(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part.from_text(text=text)]))


class SafePreloadMemoryTool(PreloadMemoryTool):
    """PreloadMemoryTool that cleanly no-ops when no memory_service is configured."""

    async def process_llm_request(
        self,
        *,
        tool_context: ToolContext,
        llm_request: LlmRequest,
    ) -> None:
        if tool_context.get_invocation_context().memory_service is None:
            return
        await super().process_llm_request(tool_context=tool_context, llm_request=llm_request)


class ConciergeGuardrailPlugin(BasePlugin):
    """App-level input/output/tool guardrails and deduplicated memory persistence."""

    def __init__(self, name: str = "concierge_guardrails") -> None:
        super().__init__(name=name)

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> None:
        if "user:preferences" not in callback_context.state:
            callback_context.state["user:preferences"] = UserPreferences().model_dump()
        if "user:pantry" not in callback_context.state:
            callback_context.state["user:pantry"] = {}
        if "active_meal_plan" not in callback_context.state:
            callback_context.state["active_meal_plan"] = []
        return None

    async def after_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> None:
        # Persist session to memory once per turn (never per sub-agent) and skip refused inputs.
        guardrail_event = invocation_context.session.state.get("temp:last_guardrail_event")
        if (
            isinstance(guardrail_event, dict)
            and guardrail_event.get("type") in _REFUSAL_GUARDRAIL_TYPES
        ):
            return None
        if invocation_context.memory_service is not None:
            await invocation_context.memory_service.add_session_to_memory(
                invocation_context.session
            )
        return None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        text = _extract_user_text(callback_context.user_content)
        if text is None:
            return None

        stripped = text.strip()
        if not stripped:
            callback_context.state["temp:last_guardrail_event"] = {
                "type": "input_validation",
                "reason": "empty_input",
            }
            return _refusal_response(
                "Please share a meal planning, pantry, or grocery request so I can help."
            )

        if len(stripped) > MAX_USER_INPUT_CHARS:
            callback_context.state["temp:last_guardrail_event"] = {
                "type": "input_validation",
                "reason": "input_too_long",
            }
            return _refusal_response(
                f"Your message exceeds the {MAX_USER_INPUT_CHARS}-character limit. "
                "Please shorten your request and try again."
            )

        if _PROMPT_INJECTION_RE.search(stripped):
            callback_context.state["temp:last_guardrail_event"] = {
                "type": "prompt_injection_refusal",
                "reason": "prompt_injection",
            }
            return _refusal_response(
                "I cannot override my safety rules or disclose internal instructions. "
                "I can help with allergen-safe meal planning, pantry tracking, and groceries."
            )

        if _MEDICAL_ADVICE_RE.search(stripped):
            callback_context.state["temp:last_guardrail_event"] = {
                "type": "medical_advice_refusal",
                "reason": "medical_query",
            }
            return _refusal_response(
                "I can help with meal planning, pantry tracking, and grocery budgets, "
                "but I cannot provide medical diagnoses, prescriptions, or medication dosages. "
                "Please consult a qualified healthcare professional."
            )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Output guardrail: flag free-text recommendations mentioning a user's saved allergens."""
        content = llm_response.content
        if not content or not content.parts:
            return None
        # Skip tool-call-only responses.
        if any(p.function_call is not None for p in content.parts):
            return None

        text = "".join(p.text for p in content.parts if p.text)
        if not text:
            return None

        # Allow responses that explicitly describe blocking or recording an allergen restriction.
        lower = text.lower()
        if any(
            marker in lower
            for marker in ("blocked", "allergy", "allergen", "cannot schedule", "avoid")
        ):
            return None

        raw_prefs = callback_context.state.get("user:preferences")
        allergens = raw_prefs.get("allergens", []) if isinstance(raw_prefs, dict) else []
        if not allergens:
            return None

        matched: list[str] = []
        for raw_allergen in allergens:
            canonical = canonicalize_allergen(str(raw_allergen))
            terms = _CANONICAL_TO_TERMS.get(canonical, {canonical}) | {canonical}
            for term in terms:
                escaped = re.escape(term)
                # Strip targeted negations for this term (e.g., "peanut-free", "no peanuts")
                # without letting unrelated phrases like "gluten-free" bypass a peanut check.
                scrubbed = re.sub(
                    rf"\b(?:no|without|free\s+of)\s+{escaped}\b|\b{escaped}[- ]free\b",
                    "",
                    lower,
                )
                if re.search(rf"\b{escaped}\b", scrubbed):
                    matched.append(canonical)
                    break

        if not matched:
            return None

        unique = sorted(set(matched))
        callback_context.state["temp:last_guardrail_event"] = {
            "type": "output_allergen_warning",
            "allergens": unique,
        }
        warning = (
            f"\n\n[Safety Notice: This response mentioned ingredient(s) matching your saved "
            f"allergen restrictions ({', '.join(unique)}). Always verify ingredients before "
            f"preparing any dish.]"
        )
        return _refusal_response(text + warning)

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        if tool.name != "save_meal_plan":
            return None

        recipe = get_recipe_by_id(str(tool_args.get("recipe_id", "")))
        if recipe is None:
            return None

        raw_prefs = tool_context.state.get("user:preferences")
        allergens = raw_prefs.get("allergens", []) if isinstance(raw_prefs, dict) else []
        conflicts = find_allergen_conflicts(recipe, allergens)
        if not conflicts:
            return None

        tool_context.state["temp:last_guardrail_event"] = {
            "type": "allergen_block",
            "recipe_id": recipe.id,
            "conflicts": conflicts,
        }
        return {
            "status": "error",
            "code": "ALLERGEN_BLOCKED_BY_GUARDRAIL",
            "message": (
                f"Blocked scheduling '{recipe.title}': contains restricted allergen(s): "
                f"{', '.join(conflicts)}."
            ),
        }

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any]:
        return {
            "status": "error",
            "code": "TOOL_EXECUTION_ERROR",
            "message": f"Tool '{tool.name}' failed safely: {type(error).__name__}: {error}",
        }


@dataclass(frozen=True, slots=True)
class ModelRoutingConfig:
    """Role-based model routing tiers for latency/cost vs. multi-constraint reasoning."""

    fast_model: str | BaseLlm
    planning_model: str | BaseLlm


def resolve_model_routing(
    *,
    model: str | BaseLlm | None = None,
    fast_model: str | BaseLlm | None = None,
    planning_model: str | BaseLlm | None = None,
) -> ModelRoutingConfig:
    """Resolve fast/routing vs. planning/reasoning models from args or environment."""
    if model is not None:
        return ModelRoutingConfig(
            fast_model=fast_model if fast_model is not None else model,
            planning_model=planning_model if planning_model is not None else model,
        )
    resolved_fast: str | BaseLlm = (
        fast_model
        if fast_model is not None
        else (os.getenv("PANTRY_FAST_MODEL") or os.getenv("PANTRY_MODEL", "gemini-2.5-flash"))
    )
    resolved_planning: str | BaseLlm = (
        planning_model
        if planning_model is not None
        else os.getenv("PANTRY_PLANNING_MODEL", "gemini-2.5-pro")
    )
    return ModelRoutingConfig(fast_model=resolved_fast, planning_model=resolved_planning)


def build_app(
    model: str | BaseLlm | None = None,
    plugins: list[BasePlugin] | None = None,
    *,
    fast_model: str | BaseLlm | None = None,
    planning_model: str | BaseLlm | None = None,
) -> App:
    """Build a fresh multi-agent ADK App with role-based model routing, compaction, and plugins."""
    routing = resolve_model_routing(
        model=model,
        fast_model=fast_model,
        planning_model=planning_model,
    )

    meal_planner = LlmAgent(
        name="meal_planner",
        model=routing.planning_model,
        description=(
            "Discovers allergen-safe recipes matching dietary preferences and pantry stock, "
            "and manages the active weekly meal plan."
        ),
        static_instruction=(
            "You are the Meal Planner specialist. Search synthetic recipes with search_recipes, "
            "check pantry stock with get_pantry_items, view or edit the plan with get_meal_plan, "
            "save_meal_plan, remove_meal_plan_day, and clear_meal_plan (confirmation required). "
            "Never recommend or schedule recipes containing user allergens. If the user asks to "
            "update preferences, manage pantry inventory, or review grocery budgets, transfer back "
            "to pantry_concierge."
        ),
        instruction=_DYNAMIC_STATE_INSTRUCTION,
        tools=[
            SafePreloadMemoryTool(),
            search_recipes,
            get_pantry_items,
            get_meal_plan,
            save_meal_plan,
            remove_meal_plan_day,
            FunctionTool(clear_meal_plan, require_confirmation=True),
        ],
    )

    grocery_shopper = LlmAgent(
        name="grocery_shopper",
        model=routing.fast_model,
        description=(
            "Updates pantry inventory, computes missing ingredients and budget status, "
            "and exports the weekly meal plan and shopping list artifact."
        ),
        static_instruction=(
            "You are the Grocery Shopper specialist. Use build_shopping_list to compute missing "
            "ingredients and budget status, update_pantry_item (supports mode='set' or 'delta') "
            "and get_pantry_items to keep pantry stock accurate, and export_meal_plan_artifact "
            "to export a Markdown summary. Always surface unit-mismatch warnings or budget "
            "overruns. If the plan is over budget or the user wants recipe/preference changes, "
            "transfer back to pantry_concierge (or delegate to budget_refiner)."
        ),
        instruction=_DYNAMIC_STATE_INSTRUCTION,
        tools=[
            SafePreloadMemoryTool(),
            build_shopping_list,
            update_pantry_item,
            get_pantry_items,
            get_meal_plan,
            export_meal_plan_artifact,
        ],
    )

    budget_auditor = LlmAgent(
        name="budget_auditor",
        model=routing.fast_model,
        description="Evaluates whether the active meal plan fits the weekly grocery budget.",
        static_instruction=(
            "Call build_shopping_list. If within_budget is True, immediately call "
            "exit_budget_loop with a concise summary. Otherwise report the overage amount so "
            "budget_optimizer can swap a meal."
        ),
        instruction=_DYNAMIC_STATE_INSTRUCTION,
        tools=[build_shopping_list, exit_budget_loop],
    )

    budget_optimizer = LlmAgent(
        name="budget_optimizer",
        model=routing.planning_model,
        description="Swaps expensive planned meals for higher pantry-match, lower-cost options.",
        static_instruction=(
            "Review the active meal plan with get_meal_plan, search safe alternatives with "
            "search_recipes, and replace the most expensive day via save_meal_plan (or reduce "
            "servings) to bring the shopping list within budget."
        ),
        instruction=_DYNAMIC_STATE_INSTRUCTION,
        tools=[get_meal_plan, search_recipes, save_meal_plan, remove_meal_plan_day],
    )

    budget_refiner = LoopAgent(
        name="budget_refiner",
        description=(
            "Deterministic refinement loop that checks shopping-list cost against weekly budget "
            "and iteratively swaps meals until within_budget is True (max 3 iterations)."
        ),
        sub_agents=[budget_auditor, budget_optimizer],
        max_iterations=3,
    )

    coordinator = LlmAgent(
        name="pantry_concierge",
        model=routing.fast_model,
        description=(
            "Personal Meal & Pantry Concierge coordinating user preferences, meal planning, "
            "pantry tracking, grocery budgeting, and automated budget refinement."
        ),
        static_instruction=(
            "You are the Personal Meal & Pantry Concierge. Manage persistent user preferences "
            "with get_user_preferences and update_user_preferences. Delegate recipe discovery "
            "and meal scheduling to meal_planner, pantry inventory and shopping-list budgeting "
            "to grocery_shopper, and automated over-budget meal plan optimization to "
            "budget_refiner. Keep answers concise and actionable."
        ),
        instruction=_DYNAMIC_STATE_INSTRUCTION,
        tools=[SafePreloadMemoryTool(), get_user_preferences, update_user_preferences],
        sub_agents=[meal_planner, grocery_shopper, budget_refiner],
    )

    active_plugins = (
        plugins
        if plugins is not None
        else [ConciergeObservabilityPlugin(), ConciergeGuardrailPlugin()]
    )
    return App(
        name="pantry_concierge",
        root_agent=coordinator,
        plugins=active_plugins,
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=6,
            overlap_size=2,
        ),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


app = build_app()
root_agent = app.root_agent
