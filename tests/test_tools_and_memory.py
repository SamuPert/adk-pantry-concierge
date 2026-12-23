"""Unit and integration tests for all 7 concierge tools, allergens, state scoping, and memory."""

from __future__ import annotations

import math

import pytest
from google.adk.memory import InMemoryMemoryService
from google.adk.models.llm_request import LlmRequest
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

from pantry_concierge.agent import build_app
from pantry_concierge.catalog import canonicalize_allergen
from pantry_concierge.cli import _turn_slice
from pantry_concierge.tools import (
    build_shopping_list,
    get_pantry_items,
    get_user_preferences,
    save_meal_plan,
    search_recipes,
    update_pantry_item,
    update_user_preferences,
)
from tests.conftest import (
    ScriptedLlm,
    make_tool_context,
    send_turn,
    text_response,
    tool_call_response,
)


class TestPreferencesAndAllergens:
    """Preference merging, validation, and allergen canonicalization."""

    def test_get_user_preferences_returns_defaults(self) -> None:
        ctx = make_tool_context()
        result = get_user_preferences(ctx)
        assert result["status"] == "ok"
        assert result["preferences"]["max_prep_minutes"] == 45
        assert result["preferences"]["weekly_budget_usd"] == 100.0
        assert result["preferences"]["allergens"] == []

    def test_update_user_preferences_merges_without_wiping_omitted_fields(self) -> None:
        ctx = make_tool_context()
        first = update_user_preferences(
            ctx,
            dietary_tags=["Vegan", "Gluten Free"],
            allergens=["peanut", "milk"],
            weekly_budget_usd=60.0,
        )
        assert first["status"] == "ok"
        assert first["preferences"]["dietary_tags"] == ["vegan", "gluten-free"]
        assert first["preferences"]["allergens"] == ["peanuts", "dairy"]

        second = update_user_preferences(ctx, weekly_budget_usd=45.0)
        assert second["status"] == "ok"
        assert second["preferences"]["weekly_budget_usd"] == 45.0
        assert second["preferences"]["allergens"] == ["peanuts", "dairy"]
        assert second["preferences"]["dietary_tags"] == ["vegan", "gluten-free"]

    @pytest.mark.parametrize(
        ("kwargs", "expected_code"),
        [
            ({"weekly_budget_usd": -10.0}, "INVALID_PREFERENCES"),
            ({"weekly_budget_usd": 0.0}, "INVALID_PREFERENCES"),
            ({"weekly_budget_usd": 5000.0}, "INVALID_PREFERENCES"),
            ({"max_prep_minutes": 2}, "INVALID_PREFERENCES"),
            ({"max_prep_minutes": 500}, "INVALID_PREFERENCES"),
            ({"dietary_tags": ["carnivore-only"]}, "INVALID_PREFERENCES"),
            ({"allergens": ["   "]}, "INVALID_PREFERENCES"),
        ],
    )
    def test_update_user_preferences_validation_errors(
        self, kwargs: dict, expected_code: str
    ) -> None:
        ctx = make_tool_context()
        result = update_user_preferences(ctx, **kwargs)
        assert result["status"] == "error"
        assert result["code"] == expected_code
        assert result["message"]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("peanut", "peanuts"),
            ("Peanut ", "peanuts"),
            ("milk", "dairy"),
            ("cheese", "dairy"),
            ("tree nuts", "tree-nuts"),
            ("tree_nut", "tree-nuts"),
            ("almond", "tree-nuts"),
            ("egg", "eggs"),
            ("wheat", "gluten"),
            ("shrimp", "shellfish"),
            ("soya", "soy"),
        ],
    )
    def test_allergen_canonicalization(self, raw: str, expected: str) -> None:
        assert canonicalize_allergen(raw) == expected


class TestPantryTools:
    """Pantry inventory CRUD and validation."""

    def test_pantry_add_update_and_remove(self) -> None:
        ctx = make_tool_context()
        assert get_pantry_items(ctx) == {"status": "ok", "items": {}, "count": 0}

        added = update_pantry_item("  Chickpeas ", 2.0, "CAN", ctx)
        assert added["status"] == "ok"
        assert added["action"] == "updated"
        assert added["items"]["chickpeas"] == {"quantity": 2.0, "unit": "can"}

        removed = update_pantry_item("chickpeas", 0, "can", ctx)
        assert removed["status"] == "ok"
        assert removed["action"] == "removed"
        assert removed["count"] == 0

    @pytest.mark.parametrize(
        ("ingredient", "quantity", "unit"),
        [
            ("", 1.0, "can"),
            ("chickpeas", 1.0, "   "),
            ("chickpeas", -1.0, "can"),
            ("chickpeas", math.nan, "can"),
            ("chickpeas", math.inf, "can"),
        ],
    )
    def test_update_pantry_item_validation_errors(
        self, ingredient: str, quantity: float, unit: str
    ) -> None:
        ctx = make_tool_context()
        result = update_pantry_item(ingredient, quantity, unit, ctx)
        assert result["status"] == "error"
        assert result["code"] == "INVALID_PANTRY_ITEM"


class TestSearchAndMealPlanTools:
    """Recipe search filtering, allergen blocking, and meal plan validation."""

    def test_search_recipes_excludes_allergen_aliases_and_sorts_by_pantry_match(self) -> None:
        ctx = make_tool_context()
        update_user_preferences(ctx, allergens=["peanut", "milk", "tree nuts", "egg"])
        update_pantry_item("chickpeas", 2.0, "can", ctx)
        update_pantry_item("spinach", 200.0, "g", ctx)
        update_pantry_item("coconut milk", 1.0, "can", ctx)

        result = search_recipes(ctx, dietary_tag="vegan")
        assert result["status"] == "ok"
        ids = [r["id"] for r in result["recipes"]]
        assert "peanut-sesame-noodles" not in ids
        assert "greek-feta-omelette" not in ids
        assert "walnut-pesto-pasta" not in ids
        # Best pantry match comes first.
        assert ids[0] == "chickpea-spinach-curry"
        assert result["recipes"][0]["pantry_match_ratio"] == 0.6

    def test_search_recipes_applies_saved_dietary_tags_when_omitted(self) -> None:
        ctx = make_tool_context()
        update_user_preferences(ctx, dietary_tags=["vegan"])
        result = search_recipes(ctx)
        assert result["status"] == "ok"
        assert all("vegan" in r["dietary_tags"] for r in result["recipes"])

    def test_search_recipes_validation_and_empty_match(self) -> None:
        ctx = make_tool_context()
        bad_tag = search_recipes(ctx, dietary_tag="invalid-tag")
        assert bad_tag["status"] == "error"
        assert bad_tag["code"] == "INVALID_FILTER"

        bad_prep = search_recipes(ctx, max_prep_minutes=0)
        assert bad_prep["status"] == "error"
        assert bad_prep["code"] == "INVALID_FILTER"

        no_match = search_recipes(ctx, query="nonexistent-dragonfruit-stew")
        assert no_match["status"] == "error"
        assert no_match["code"] == "NO_RECIPES_FOUND"

    def test_save_meal_plan_validation_and_allergen_blocking(self) -> None:
        ctx = make_tool_context()
        update_user_preferences(ctx, allergens=["peanut", "tree nuts", "egg", "milk"])

        assert save_meal_plan("", "chickpea-spinach-curry", ctx)["code"] == "INVALID_MEAL_PLAN"
        assert (
            save_meal_plan("Monday", "chickpea-spinach-curry", ctx, servings=0)["code"]
            == "INVALID_MEAL_PLAN"
        )
        assert (
            save_meal_plan("Monday", "chickpea-spinach-curry", ctx, servings=13)["code"]
            == "INVALID_MEAL_PLAN"
        )
        assert save_meal_plan("Monday", "missing-recipe-id", ctx)["code"] == "RECIPE_NOT_FOUND"

        # Canonicalized allergen conflicts are blocked directly in save_meal_plan.
        for unsafe_id in ("peanut-sesame-noodles", "walnut-pesto-pasta", "greek-feta-omelette"):
            blocked = save_meal_plan("Monday", unsafe_id, ctx)
            assert blocked["status"] == "error"
            assert blocked["code"] == "ALLERGEN_CONFLICT"

        # Safe recipe succeeds and upserts on the same day.
        saved = save_meal_plan("Monday", "chickpea-spinach-curry", ctx, servings=2)
        assert saved["status"] == "ok"
        assert len(saved["meal_plan"]) == 1

        replaced = save_meal_plan("monday", "mediterranean-quinoa-bowl", ctx, servings=4)
        assert replaced["status"] == "ok"
        assert len(replaced["meal_plan"]) == 1
        assert replaced["entry"]["recipe_id"] == "mediterranean-quinoa-bowl"
        assert replaced["entry"]["servings"] == 4


class TestShoppingListTool:
    """Pantry subtraction, unit-mismatch warnings, and budget checks."""

    def test_empty_meal_plan_returns_structured_error(self) -> None:
        ctx = make_tool_context()
        result = build_shopping_list(ctx)
        assert result["status"] == "error"
        assert result["code"] == "EMPTY_MEAL_PLAN"

    def test_pantry_subtraction_unit_mismatch_warning_and_over_budget(self) -> None:
        ctx = make_tool_context()
        update_user_preferences(ctx, weekly_budget_usd=5.0)
        # Matching unit: fully covers 2 cans chickpeas and partially covers 200g spinach.
        update_pantry_item("chickpeas", 2.0, "can", ctx)
        update_pantry_item("spinach", 50.0, "g", ctx)
        # Mismatched unit: pantry has "cup", recipe needs "g".
        update_pantry_item("brown rice", 1.0, "cup", ctx)
        save_meal_plan("Monday", "chickpea-spinach-curry", ctx, servings=2)

        result = build_shopping_list(ctx)
        assert result["status"] == "ok"
        by_name = {item["ingredient"]: item for item in result["items"]}

        # Fully stocked ingredient omitted; partially stocked subtracted.
        assert "chickpeas" not in by_name
        assert by_name["spinach"]["needed_qty"] == 150.0

        # Mismatched unit keeps full recipe quantity and appends a warning.
        assert by_name["brown rice"]["needed_qty"] == 200.0
        assert len(result["warnings"]) == 1
        assert "brown rice" in result["warnings"][0]
        assert "cup" in result["warnings"][0] and "g" in result["warnings"][0]

        # Budget overrun detected accurately.
        assert result["total_estimated_usd"] > 5.0
        assert result["within_budget"] is False
        assert result["over_budget_by_usd"] == round(result["total_estimated_usd"] - 5.0, 2)


class TestStateScopingAndMemory:
    """Cross-session user state persistence, session isolation, and memory service behavior."""

    async def test_user_state_persists_across_sessions_while_meal_plan_is_session_scoped(
        self,
        session_service: InMemorySessionService,
        memory_service: InMemoryMemoryService,
    ) -> None:
        memory_preloaded_in_session_2 = False

        def handler(req: LlmRequest, _: int):
            nonlocal memory_preloaded_in_session_2
            last_user_text, responses, has_memory = _turn_slice(req)
            if has_memory and "remember my peanut" in last_user_text.lower():
                memory_preloaded_in_session_2 = True

            available = set(req.tools_dict.keys())
            fresps = [r.name for r in responses if r.name]

            if "setup turn" in last_user_text.lower():
                if (
                    "update_user_preferences" in available
                    and "update_user_preferences" not in fresps
                ):
                    return tool_call_response(
                        (
                            "update_user_preferences",
                            {"dietary_tags": ["vegan"], "allergens": ["peanut"]},
                        )
                    )
                if "update_pantry_item" not in available:
                    return tool_call_response(
                        ("transfer_to_agent", {"agent_name": "grocery_shopper"})
                    )
                if "update_pantry_item" not in fresps:
                    return tool_call_response(
                        (
                            "update_pantry_item",
                            {"ingredient": "chickpeas", "quantity": 2.0, "unit": "can"},
                        )
                    )
                return text_response("Saved peanut allergy, vegan diet, and chickpeas.")

            if "plan turn" in last_user_text.lower():
                if "save_meal_plan" not in available:
                    return tool_call_response(("transfer_to_agent", {"agent_name": "meal_planner"}))
                if "save_meal_plan" not in fresps:
                    return tool_call_response(
                        (
                            "save_meal_plan",
                            {"day": "Monday", "recipe_id": "chickpea-spinach-curry", "servings": 2},
                        )
                    )
                return text_response("Planned Chickpea & Spinach Curry for Monday.")

            return text_response("Recalled preferences across sessions.")

        concierge_app = build_app(model=ScriptedLlm(handler=handler))
        runner = Runner(
            app=concierge_app,
            session_service=session_service,
            memory_service=memory_service,
        )

        user_id = "user-scope-1"
        await session_service.create_session(
            app_name=concierge_app.name, user_id=user_id, session_id="s1"
        )
        await session_service.create_session(
            app_name=concierge_app.name, user_id=user_id, session_id="s2"
        )

        await send_turn(runner, user_id=user_id, session_id="s1", prompt="Setup turn: peanut vegan")
        await send_turn(runner, user_id=user_id, session_id="s1", prompt="Plan turn: Monday")
        await send_turn(
            runner,
            user_id=user_id,
            session_id="s2",
            prompt="What do you remember my peanut allergy and vegan diet?",
        )

        s1 = await session_service.get_session(
            app_name=concierge_app.name, user_id=user_id, session_id="s1"
        )
        s2 = await session_service.get_session(
            app_name=concierge_app.name, user_id=user_id, session_id="s2"
        )
        assert s1 is not None and s2 is not None

        # user:* state persists across sessions for the same user.
        assert s2.state["user:preferences"]["allergens"] == ["peanuts"]
        assert s2.state["user:preferences"]["dietary_tags"] == ["vegan"]
        assert s2.state["user:pantry"]["chickpeas"] == {"quantity": 2.0, "unit": "can"}

        # active_meal_plan is session-scoped (populated in s1, empty in fresh s2).
        assert len(s1.state["active_meal_plan"]) == 1
        assert s2.state["active_meal_plan"] == []

        # InMemoryMemoryService recalls cross-session facts and SafePreloadMemoryTool injects them.
        search_res = await memory_service.search_memory(
            app_name=concierge_app.name, user_id=user_id, query="peanut vegan"
        )
        assert len(search_res.memories) >= 1
        assert memory_preloaded_in_session_2 is True

    async def test_safe_preload_memory_tool_noops_when_memory_service_is_none(
        self,
        session_service: InMemorySessionService,
    ) -> None:
        concierge_app = build_app(model=ScriptedLlm([text_response("Hello without memory!")]))
        runner = Runner(
            app=concierge_app,
            session_service=session_service,
            memory_service=None,
        )
        await session_service.create_session(
            app_name=concierge_app.name, user_id="u-nomem", session_id="s-nomem"
        )

        reply, _ = await send_turn(
            runner,
            user_id="u-nomem",
            session_id="s-nomem",
            prompt="Hi, help me plan dinner.",
        )
        assert reply == "Hello without memory!"
