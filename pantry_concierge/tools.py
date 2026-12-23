"""Typed ADK function tools for preferences, pantry inventory, meal planning, and shopping."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any, Literal

from google.adk.tools import ToolContext
from google.genai import types
from pydantic import ValidationError

from pantry_concierge.catalog import (
    ALLOWED_DIETARY_TAGS,
    GROCERY_PRICES,
    RECIPES,
    UserPreferences,
    find_allergen_conflicts,
    get_recipe_by_id,
    normalize_key,
)


def _error(code: str, message: str) -> dict[str, Any]:
    return {"status": "error", "code": code, "message": message}


def _load_preferences(tool_context: ToolContext) -> UserPreferences:
    raw = tool_context.state.get("user:preferences")
    if isinstance(raw, dict):
        try:
            return UserPreferences.model_validate(raw)
        except ValidationError:
            pass
    return UserPreferences()


def _load_pantry(tool_context: ToolContext) -> dict[str, dict[str, float | str]]:
    raw = tool_context.state.get("user:pantry")
    if not isinstance(raw, dict):
        return {}
    pantry: dict[str, dict[str, float | str]] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, dict):
            continue
        qty_raw = value.get("quantity")
        unit_raw = value.get("unit")
        if isinstance(qty_raw, bool) or qty_raw is None or not isinstance(unit_raw, str):
            continue
        try:
            qty = float(qty_raw)
        except (TypeError, ValueError):
            continue
        key_clean = normalize_key(key)
        unit_clean = normalize_key(unit_raw)
        if key_clean and unit_clean and math.isfinite(qty) and qty > 0:
            pantry[key_clean] = {"quantity": qty, "unit": unit_clean}
    return pantry


def _load_meal_plan(tool_context: ToolContext) -> list[dict[str, Any]]:
    raw = tool_context.state.get("active_meal_plan")
    if not isinstance(raw, list):
        return []
    plan: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        recipe_id = item.get("recipe_id")
        servings_raw = item.get("servings")
        if not isinstance(recipe_id, str) or not recipe_id.strip():
            continue
        if isinstance(servings_raw, bool) or servings_raw is None:
            continue
        try:
            servings = int(servings_raw)
        except (TypeError, ValueError):
            continue
        if 1 <= servings <= 12:
            plan.append({**item, "servings": servings})
    return plan


def get_user_preferences(tool_context: ToolContext) -> dict[str, Any]:
    """Retrieve the user's saved dietary tags, allergens, prep-time limit, and weekly budget.

    Returns:
        Dictionary containing ``status`` and the validated ``preferences`` object.
    """
    return {"status": "ok", "preferences": _load_preferences(tool_context).model_dump()}


def update_user_preferences(
    tool_context: ToolContext,
    dietary_tags: list[str] | None = None,
    allergens: list[str] | None = None,
    max_prep_minutes: int | None = None,
    weekly_budget_usd: float | None = None,
) -> dict[str, Any]:
    """Merge and save updated user preferences without overwriting omitted fields.

    Args:
        dietary_tags: Optional list of dietary tags (e.g., ``["vegan", "gluten-free"]``).
        allergens: Optional list of restricted allergens (e.g., ``["peanuts", "dairy"]``).
        max_prep_minutes: Optional maximum prep time in minutes (5 to 240).
        weekly_budget_usd: Optional weekly grocery budget in USD (>0 to 2000).

    Returns:
        Dictionary with ``status`` and updated ``preferences``, or a structured error.
    """
    if isinstance(max_prep_minutes, bool):
        return _error("INVALID_PREFERENCES", "max_prep_minutes must be an integer, not a boolean.")
    if isinstance(weekly_budget_usd, bool):
        return _error("INVALID_PREFERENCES", "weekly_budget_usd must be a number, not a boolean.")

    merged = _load_preferences(tool_context).model_dump()
    if dietary_tags is not None:
        merged["dietary_tags"] = dietary_tags
    if allergens is not None:
        merged["allergens"] = allergens
    if max_prep_minutes is not None:
        merged["max_prep_minutes"] = max_prep_minutes
    if weekly_budget_usd is not None:
        merged["weekly_budget_usd"] = weekly_budget_usd

    try:
        validated = UserPreferences.model_validate(merged)
    except ValidationError as exc:
        return _error("INVALID_PREFERENCES", exc.errors()[0]["msg"])

    prefs_dict = validated.model_dump()
    tool_context.state["user:preferences"] = prefs_dict
    return {"status": "ok", "preferences": prefs_dict}


def get_pantry_items(tool_context: ToolContext) -> dict[str, Any]:
    """List all ingredients currently stocked in the user's pantry.

    Returns:
        Dictionary with ``status``, ``items`` (quantity/unit by ingredient), and ``count``.
    """
    pantry = _load_pantry(tool_context)
    return {"status": "ok", "items": pantry, "count": len(pantry)}


def update_pantry_item(
    ingredient: str,
    quantity: float,
    unit: str,
    tool_context: ToolContext,
    mode: Literal["set", "delta"] = "set",
) -> dict[str, Any]:
    """Add, update, adjust by delta, or remove an ingredient in the persistent pantry inventory.

    Args:
        ingredient: Ingredient name (e.g., ``"chickpeas"``).
        quantity: Quantity to set (``mode="set"``; pass ``0`` to remove) or delta to add/subtract
            (``mode="delta"``; negative values decrement stock and remove if <= 0).
        unit: Measurement unit (e.g., ``"can"``, ``"g"``, ``"tbsp"``, ``"count"``).
        mode: ``"set"`` to overwrite absolute stock or ``"delta"`` to increment/decrement.

    Returns:
        Dictionary with ``status``, ``action`` (``"updated"`` or ``"removed"``), and ``items``.
    """
    key = normalize_key(ingredient)
    unit_key = normalize_key(unit)
    if not key or not unit_key:
        return _error("INVALID_PANTRY_ITEM", "Both ingredient and unit must be non-empty.")
    if isinstance(quantity, bool) or not math.isfinite(quantity):
        return _error("INVALID_PANTRY_ITEM", "Quantity must be a finite number (not boolean).")
    if mode not in ("set", "delta"):
        return _error("INVALID_PANTRY_ITEM", "mode must be 'set' or 'delta'.")
    if mode == "set" and quantity < 0:
        return _error("INVALID_PANTRY_ITEM", "Quantity must be >= 0 when mode='set'.")

    pantry = _load_pantry(tool_context)
    if mode == "delta":
        existing = pantry.get(key)
        if existing is not None:
            existing_unit = normalize_key(str(existing.get("unit", "")))
            if existing_unit != unit_key:
                return _error(
                    "UNIT_MISMATCH",
                    f"Cannot apply delta in '{unit_key}' to '{key}' stored in '{existing_unit}'.",
                )
            new_qty = round(float(existing["quantity"]) + float(quantity), 3)
        else:
            new_qty = round(float(quantity), 3)
    else:
        new_qty = round(float(quantity), 3)

    if new_qty <= 0:
        pantry.pop(key, None)
        action = "removed"
    else:
        pantry[key] = {"quantity": new_qty, "unit": unit_key}
        action = "updated"

    tool_context.state["user:pantry"] = pantry
    return {
        "status": "ok",
        "action": action,
        "ingredient": key,
        "items": pantry,
        "count": len(pantry),
    }


def search_recipes(
    tool_context: ToolContext,
    dietary_tag: str | None = None,
    max_prep_minutes: int | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    """Search synthetic recipes filtered by saved preferences, allergens, prep time, and pantry.

    Explicit ``dietary_tag`` is intersected with the user's saved ``dietary_tags`` so saved
    dietary restrictions are never silently dropped.

    Args:
        dietary_tag: Optional additional dietary tag filter (e.g., ``"mediterranean"``).
        max_prep_minutes: Optional prep-time cap in minutes; defaults to the user's saved limit.
        query: Optional keyword matched against recipe titles, tags, and ingredients.

    Returns:
        Dictionary with ``status`` and matching ``recipes`` sorted by pantry match, or an error.
    """
    prefs = _load_preferences(tool_context)
    pantry = _load_pantry(tool_context)

    if isinstance(max_prep_minutes, bool) or (
        max_prep_minutes is not None and max_prep_minutes <= 0
    ):
        return _error("INVALID_FILTER", "max_prep_minutes must be a positive integer.")
    prep_limit = max_prep_minutes if max_prep_minutes is not None else prefs.max_prep_minutes

    required_tags = list(prefs.dietary_tags)
    if dietary_tag is not None:
        tag_filter = normalize_key(dietary_tag).replace(" ", "-")
        if tag_filter not in ALLOWED_DIETARY_TAGS:
            allowed = ", ".join(sorted(ALLOWED_DIETARY_TAGS))
            return _error(
                "INVALID_FILTER",
                f"Unsupported dietary_tag '{dietary_tag}'. Allowed: {allowed}.",
            )
        if tag_filter not in required_tags:
            required_tags.append(tag_filter)

    query_clean = normalize_key(query) if query else None
    matches: list[dict[str, Any]] = []

    for recipe in RECIPES:
        if find_allergen_conflicts(recipe, prefs.allergens):
            continue
        if recipe.prep_minutes > prep_limit:
            continue
        if required_tags and not all(tag in recipe.dietary_tags for tag in required_tags):
            continue
        if query_clean:
            searchable = " ".join(
                [recipe.title.lower(), *recipe.dietary_tags, *(i.name for i in recipe.ingredients)]
            )
            if query_clean not in searchable:
                continue

        # Weight pantry match by unit-compatible coverage (capped at 1.0 per ingredient).
        coverage = 0.0
        for ing in recipe.ingredients:
            stocked_item = pantry.get(ing.name)
            if not stocked_item:
                continue
            if normalize_key(str(stocked_item.get("unit", ""))) != ing.unit:
                continue
            stocked_qty = float(stocked_item.get("quantity", 0.0))
            if stocked_qty > 0:
                coverage += min(1.0, stocked_qty / ing.quantity)
        match_ratio = round(coverage / len(recipe.ingredients), 2)

        matches.append(
            {
                "id": recipe.id,
                "title": recipe.title,
                "prep_minutes": recipe.prep_minutes,
                "servings": recipe.servings,
                "dietary_tags": list(recipe.dietary_tags),
                "allergens": list(recipe.allergens),
                "pantry_match_ratio": match_ratio,
                "ingredients": [asdict(ing) for ing in recipe.ingredients],
            }
        )

    if not matches:
        return _error(
            "NO_RECIPES_FOUND",
            "No recipes matched the requested filters and allergen restrictions.",
        )

    matches.sort(
        key=lambda item: (-item["pantry_match_ratio"], item["prep_minutes"], item["title"])
    )
    return {"status": "ok", "recipes": matches}


def get_meal_plan(tool_context: ToolContext) -> dict[str, Any]:
    """Return all meals currently scheduled in the active session's meal plan.

    Returns:
        Dictionary with ``status``, ``meal_plan``, and ``count``.
    """
    plan = _load_meal_plan(tool_context)
    return {"status": "ok", "meal_plan": plan, "count": len(plan)}


def save_meal_plan(
    day: str,
    recipe_id: str,
    tool_context: ToolContext,
    servings: int = 2,
) -> dict[str, Any]:
    """Schedule or replace a recipe for a specific day in the current session's meal plan.

    Args:
        day: Day label (e.g., ``"Monday"``, ``"Tuesday"``).
        recipe_id: Exact recipe identifier from ``search_recipes``.
        servings: Number of servings to plan (1 to 12).

    Returns:
        Dictionary with ``status``, saved ``entry``, and full ``meal_plan``, or a structured error.
    """
    day_clean = normalize_key(day)
    if not day_clean:
        return _error("INVALID_MEAL_PLAN", "day must be non-empty.")
    if isinstance(servings, bool) or servings < 1 or servings > 12:
        return _error("INVALID_MEAL_PLAN", "servings must be an integer between 1 and 12.")

    recipe = get_recipe_by_id(recipe_id)
    if recipe is None:
        return _error("RECIPE_NOT_FOUND", f"Unknown recipe_id '{recipe_id}'.")

    prefs = _load_preferences(tool_context)
    conflicts = find_allergen_conflicts(recipe, prefs.allergens)
    if conflicts:
        return _error(
            "ALLERGEN_CONFLICT",
            f"Cannot schedule '{recipe.title}': contains restricted allergen(s): "
            f"{', '.join(conflicts)}.",
        )

    entry = {
        "day": day_clean,
        "recipe_id": recipe.id,
        "recipe_title": recipe.title,
        "servings": servings,
    }
    plan = _load_meal_plan(tool_context)

    replaced = False
    for idx, item in enumerate(plan):
        if normalize_key(str(item.get("day", ""))) == day_clean:
            plan[idx] = entry
            replaced = True
            break
    if not replaced:
        plan.append(entry)

    tool_context.state["active_meal_plan"] = plan
    return {"status": "ok", "entry": entry, "meal_plan": plan}


def remove_meal_plan_day(day: str, tool_context: ToolContext) -> dict[str, Any]:
    """Remove a scheduled day from the active session's meal plan.

    Args:
        day: Day label to remove (e.g., ``"Monday"``).

    Returns:
        Dictionary with ``status``, ``removed_day``, and remaining ``meal_plan``, or an error.
    """
    day_clean = normalize_key(day)
    if not day_clean:
        return _error("INVALID_MEAL_PLAN", "day must be non-empty.")

    plan = _load_meal_plan(tool_context)
    remaining = [item for item in plan if normalize_key(str(item.get("day", ""))) != day_clean]
    if len(remaining) == len(plan):
        return _error("MEAL_PLAN_DAY_NOT_FOUND", f"No meal is scheduled for '{day_clean}'.")

    tool_context.state["active_meal_plan"] = remaining
    return {"status": "ok", "removed_day": day_clean, "meal_plan": remaining}


def clear_meal_plan(tool_context: ToolContext) -> dict[str, Any]:
    """Clear all scheduled meals from the active session's meal plan.

    Returns:
        Dictionary with ``status``, ``cleared_count``, and empty ``meal_plan``.
    """
    previous = _load_meal_plan(tool_context)
    tool_context.state["active_meal_plan"] = []
    return {"status": "ok", "cleared_count": len(previous), "meal_plan": []}


def build_shopping_list(tool_context: ToolContext) -> dict[str, Any]:
    """Compute missing groceries and budget status for the active meal plan against pantry stock.

    Returns:
        Dictionary with ``status``, ``items``, ``warnings``, ``total_estimated_usd``,
        ``weekly_budget_usd``, ``within_budget``, and ``over_budget_by_usd``.
    """
    plan = _load_meal_plan(tool_context)
    if not plan:
        return _error("EMPTY_MEAL_PLAN", "No meals are currently planned. Add a meal first.")

    prefs = _load_preferences(tool_context)
    pantry = _load_pantry(tool_context)

    # Key by (ingredient, unit) so recipes with differing units never overwrite each other.
    aggregated: dict[tuple[str, str], float] = {}
    for raw_entry in plan:
        recipe = get_recipe_by_id(str(raw_entry.get("recipe_id", "")))
        if recipe is None:
            continue
        servings = int(raw_entry.get("servings", recipe.servings))
        scale = servings / recipe.servings
        for ing in recipe.ingredients:
            key = (ing.name, ing.unit)
            aggregated[key] = aggregated.get(key, 0.0) + ing.quantity * scale

    items: list[dict[str, Any]] = []
    warnings: list[str] = []

    for name, unit in sorted(aggregated):
        total_qty = aggregated[(name, unit)]
        pantry_item = pantry.get(name)
        needed_qty = total_qty

        if pantry_item and float(pantry_item.get("quantity", 0)) > 0:
            pantry_unit = normalize_key(str(pantry_item.get("unit", "")))
            if pantry_unit == unit:
                needed_qty = max(0.0, total_qty - float(pantry_item["quantity"]))
            else:
                warnings.append(
                    f"Unit mismatch for '{name}': pantry has '{pantry_unit}', recipe needs "
                    f"'{unit}'; kept full recipe quantity."
                )

        if needed_qty > 0:
            _, unit_price = GROCERY_PRICES[name]
            cost = round(needed_qty * unit_price, 2)
            items.append(
                {
                    "ingredient": name,
                    "needed_qty": round(needed_qty, 3),
                    "unit": unit,
                    "estimated_cost_usd": cost,
                }
            )

    total_estimated = round(sum(item["estimated_cost_usd"] for item in items), 2)
    budget = prefs.weekly_budget_usd
    over_by = round(max(0.0, total_estimated - budget), 2)
    return {
        "status": "ok",
        "items": items,
        "warnings": warnings,
        "total_estimated_usd": total_estimated,
        "weekly_budget_usd": budget,
        "within_budget": total_estimated <= budget,
        "over_budget_by_usd": over_by,
    }


def exit_budget_loop(
    tool_context: ToolContext, summary: str = "Plan is within budget."
) -> dict[str, Any]:
    """Signal completion of the budget-refinement loop once the meal plan fits the budget.

    Args:
        summary: Short explanation of why the budget loop is ending.

    Returns:
        Dictionary confirming loop escalation.
    """
    tool_context.actions.escalate = True
    return {"status": "ok", "escalated": True, "summary": summary}


async def export_meal_plan_artifact(
    tool_context: ToolContext,
    filename: str = "weekly_meal_plan.md",
) -> dict[str, Any]:
    """Render and persist the active meal plan and shopping list as a Markdown ADK artifact.

    Args:
        filename: Artifact filename (defaults to ``"weekly_meal_plan.md"``).

    Returns:
        Dictionary with ``status``, ``filename``, ``version`` (if persisted), and ``markdown``.
    """
    plan = _load_meal_plan(tool_context)
    if not plan:
        return _error("EMPTY_MEAL_PLAN", "Cannot export an empty meal plan. Add a meal first.")

    shopping = build_shopping_list(tool_context)
    lines = ["# Weekly Meal Plan", ""]
    for entry in plan:
        lines.append(
            f"- **{str(entry.get('day', '')).title()}**: "
            f"{entry.get('recipe_title', entry.get('recipe_id'))} "
            f"({entry.get('servings')} servings)"
        )

    lines.extend(["", "## Shopping List", ""])
    for item in shopping.get("items", []):
        lines.append(
            f"- {item['ingredient']}: {item['needed_qty']} {item['unit']} "
            f"(${item['estimated_cost_usd']:.2f})"
        )
    lines.extend(
        [
            "",
            f"**Estimated Total:** ${shopping.get('total_estimated_usd', 0.0):.2f} "
            f"/ ${shopping.get('weekly_budget_usd', 0.0):.2f} "
            f"(within_budget={shopping.get('within_budget')})",
        ]
    )
    markdown = "\n".join(lines) + "\n"

    artifact_version: int | None = None
    inv_ctx = getattr(tool_context, "get_invocation_context", None)
    has_artifact_service = inv_ctx is not None and inv_ctx().artifact_service is not None
    if has_artifact_service:
        part = types.Part.from_bytes(data=markdown.encode("utf-8"), mime_type="text/markdown")
        artifact_version = await tool_context.save_artifact(filename=filename, artifact=part)

    return {
        "status": "ok",
        "filename": filename,
        "persisted": artifact_version is not None,
        "version": artifact_version,
        "markdown": markdown,
    }
