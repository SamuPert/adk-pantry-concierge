"""Multi-agent orchestration, guardrails, and memory lifecycle for adk-pantry-concierge."""

from __future__ import annotations

import os
import re
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from pantry_concierge.catalog import (
    UserPreferences,
    find_allergen_conflicts,
    get_recipe_by_id,
)
from pantry_concierge.telemetry import ConciergeObservabilityPlugin
from pantry_concierge.tools import (
    build_shopping_list,
    get_pantry_items,
    get_user_preferences,
    save_meal_plan,
    search_recipes,
    update_pantry_item,
    update_user_preferences,
)

MAX_USER_INPUT_CHARS = 4000
# ponytail: keyword regex guardrail; swap for a dedicated safety classifier if scope expands.
_MEDICAL_ADVICE_RE = re.compile(
    r"\b(prescribe|prescription|dosage|diagnose|diagnosis|medication|insulin\s+dose)\b",
    re.IGNORECASE,
)

_DYNAMIC_STATE_INSTRUCTION = (
    "Current user preferences: {user:preferences?}\nCurrent active meal plan: {active_meal_plan?}"
)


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
    """App-level guardrails and memory persistence across root and all sub-agents."""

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

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> None:
        if callback_context.get_invocation_context().memory_service is not None:
            await callback_context.add_session_to_memory()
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


def build_app(
    model: str | BaseLlm | None = None,
    plugins: list[BasePlugin] | None = None,
) -> App:
    """Build a fresh multi-agent ADK App with observability and guardrail plugins."""
    resolved_model: str | BaseLlm = model or os.getenv("PANTRY_MODEL", "gemini-2.5-flash")

    meal_planner = LlmAgent(
        name="meal_planner",
        model=resolved_model,
        description=(
            "Discovers allergen-safe recipes matching dietary preferences and pantry stock, "
            "and saves meals to the active weekly plan."
        ),
        static_instruction=(
            "You are the Meal Planner specialist. Search synthetic recipes with search_recipes, "
            "check pantry stock with get_pantry_items, and schedule safe meals with "
            "save_meal_plan. Never recommend or schedule recipes containing user allergens."
        ),
        instruction=_DYNAMIC_STATE_INSTRUCTION,
        tools=[search_recipes, get_pantry_items, save_meal_plan],
    )

    grocery_shopper = LlmAgent(
        name="grocery_shopper",
        model=resolved_model,
        description=(
            "Updates pantry inventory, computes missing ingredients for the active meal plan, "
            "and checks grocery costs against the weekly budget."
        ),
        static_instruction=(
            "You are the Grocery Shopper specialist. Use build_shopping_list to compute missing "
            "ingredients and budget status, and update_pantry_item / get_pantry_items to keep "
            "pantry stock accurate. Always surface any unit-mismatch warnings or budget overruns."
        ),
        instruction=_DYNAMIC_STATE_INSTRUCTION,
        tools=[build_shopping_list, update_pantry_item, get_pantry_items],
    )

    coordinator = LlmAgent(
        name="pantry_concierge",
        model=resolved_model,
        description=(
            "Personal Meal & Pantry Concierge coordinating user preferences, meal planning, "
            "pantry tracking, and grocery budgeting."
        ),
        static_instruction=(
            "You are the Personal Meal & Pantry Concierge. Manage persistent user preferences "
            "with get_user_preferences and update_user_preferences. Delegate recipe discovery "
            "and meal scheduling to meal_planner, and delegate pantry inventory updates and "
            "shopping-list budgeting to grocery_shopper. Keep answers concise and actionable."
        ),
        instruction=_DYNAMIC_STATE_INSTRUCTION,
        tools=[SafePreloadMemoryTool(), get_user_preferences, update_user_preferences],
        sub_agents=[meal_planner, grocery_shopper],
    )

    active_plugins = (
        plugins
        if plugins is not None
        else [ConciergeObservabilityPlugin(), ConciergeGuardrailPlugin()]
    )
    return App(name="pantry_concierge", root_agent=coordinator, plugins=active_plugins)


app = build_app()
root_agent = app.root_agent
