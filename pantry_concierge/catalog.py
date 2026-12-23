"""Synthetic recipe catalog, grocery prices, and Pydantic schemas."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field, field_validator

ALLOWED_DIETARY_TAGS: frozenset[str] = frozenset(
    {
        "vegan",
        "vegetarian",
        "gluten-free",
        "dairy-free",
        "high-protein",
        "low-carb",
        "mediterranean",
    }
)

ALLERGEN_ALIASES: dict[str, str] = {
    "peanut": "peanuts",
    "peanuts": "peanuts",
    "tree nut": "tree-nuts",
    "tree nuts": "tree-nuts",
    "tree-nut": "tree-nuts",
    "tree-nuts": "tree-nuts",
    "treenut": "tree-nuts",
    "treenuts": "tree-nuts",
    "almond": "tree-nuts",
    "almonds": "tree-nuts",
    "walnut": "tree-nuts",
    "walnuts": "tree-nuts",
    "cashew": "tree-nuts",
    "cashews": "tree-nuts",
    "pecan": "tree-nuts",
    "pecans": "tree-nuts",
    "hazelnut": "tree-nuts",
    "hazelnuts": "tree-nuts",
    "pistachio": "tree-nuts",
    "pistachios": "tree-nuts",
    "egg": "eggs",
    "eggs": "eggs",
    "milk": "dairy",
    "cheese": "dairy",
    "butter": "dairy",
    "cream": "dairy",
    "yogurt": "dairy",
    "lactose": "dairy",
    "whey": "dairy",
    "casein": "dairy",
    "dairy": "dairy",
    "wheat": "gluten",
    "gluten": "gluten",
    "shrimp": "shellfish",
    "prawn": "shellfish",
    "prawns": "shellfish",
    "crab": "shellfish",
    "lobster": "shellfish",
    "shellfish": "shellfish",
    "fish": "fish",
    "salmon": "fish",
    "tuna": "fish",
    "cod": "fish",
    "soya": "soy",
    "soybean": "soy",
    "soybeans": "soy",
    "tofu": "soy",
    "soy": "soy",
    "sesame": "sesame",
    "sesame seed": "sesame",
    "sesame seeds": "sesame",
    "tahini": "sesame",
}


def normalize_key(value: str) -> str:
    """Normalize text keys to lowercase single-spaced strings."""
    return " ".join(value.strip().lower().split())


def canonicalize_allergen(value: str) -> str:
    """Map singular/plural/synonym allergen names to canonical identifiers."""
    cleaned = normalize_key(value).replace("_", " ")
    return ALLERGEN_ALIASES.get(cleaned, cleaned.replace(" ", "-"))


class UserPreferences(BaseModel):
    """Persistent user dietary, allergen, time, and budget preferences."""

    dietary_tags: list[str] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)
    max_prep_minutes: int = Field(default=45, ge=5, le=240)
    weekly_budget_usd: float = Field(default=100.0, gt=0.0, le=2000.0)

    @field_validator("dietary_tags")
    @classmethod
    def _validate_dietary_tags(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for raw in values:
            tag = normalize_key(raw).replace(" ", "-")
            if tag not in ALLOWED_DIETARY_TAGS:
                allowed = ", ".join(sorted(ALLOWED_DIETARY_TAGS))
                raise ValueError(f"Unsupported dietary tag '{raw}'. Allowed: {allowed}.")
            if tag not in normalized:
                normalized.append(tag)
        return normalized

    @field_validator("allergens")
    @classmethod
    def _validate_allergens(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for raw in values:
            allergen = canonicalize_allergen(raw)
            if not allergen:
                raise ValueError("Allergen entries cannot be empty.")
            if allergen not in normalized:
                normalized.append(allergen)
        return normalized


@dataclass(frozen=True, slots=True)
class IngredientSpec:
    """Single ingredient requirement for a recipe."""

    name: str
    quantity: float
    unit: str


@dataclass(frozen=True, slots=True)
class Recipe:
    """Synthetic recipe entry in the local catalog."""

    id: str
    title: str
    prep_minutes: int
    servings: int
    dietary_tags: tuple[str, ...]
    allergens: tuple[str, ...]
    ingredients: tuple[IngredientSpec, ...]


# Static synthetic recipe catalog used for deterministic offline evaluation and demos.
RECIPES: tuple[Recipe, ...] = (
    Recipe(
        id="chickpea-spinach-curry",
        title="Quick Chickpea & Spinach Curry",
        prep_minutes=20,
        servings=2,
        dietary_tags=("vegan", "vegetarian", "gluten-free", "dairy-free", "high-protein"),
        allergens=(),
        ingredients=(
            IngredientSpec(name="chickpeas", quantity=2.0, unit="can"),
            IngredientSpec(name="spinach", quantity=200.0, unit="g"),
            IngredientSpec(name="coconut milk", quantity=1.0, unit="can"),
            IngredientSpec(name="brown rice", quantity=200.0, unit="g"),
            IngredientSpec(name="curry powder", quantity=2.0, unit="tbsp"),
        ),
    ),
    Recipe(
        id="mediterranean-quinoa-bowl",
        title="Mediterranean Quinoa & Lentil Bowl",
        prep_minutes=25,
        servings=2,
        dietary_tags=("vegan", "vegetarian", "gluten-free", "dairy-free", "mediterranean"),
        allergens=(),
        ingredients=(
            IngredientSpec(name="quinoa", quantity=180.0, unit="g"),
            IngredientSpec(name="lentils", quantity=1.0, unit="can"),
            IngredientSpec(name="cucumber", quantity=1.0, unit="count"),
            IngredientSpec(name="cherry tomatoes", quantity=200.0, unit="g"),
            IngredientSpec(name="olive oil", quantity=2.0, unit="tbsp"),
        ),
    ),
    Recipe(
        id="roasted-veggie-tacos",
        title="Smoky Black Bean & Sweet Potato Tacos",
        prep_minutes=30,
        servings=2,
        dietary_tags=("vegan", "vegetarian", "gluten-free", "dairy-free"),
        allergens=(),
        ingredients=(
            IngredientSpec(name="black beans", quantity=1.0, unit="can"),
            IngredientSpec(name="sweet potato", quantity=300.0, unit="g"),
            IngredientSpec(name="corn tortillas", quantity=6.0, unit="count"),
            IngredientSpec(name="avocado", quantity=1.0, unit="count"),
            IngredientSpec(name="lime", quantity=1.0, unit="count"),
        ),
    ),
    Recipe(
        id="peanut-sesame-noodles",
        title="Spicy Peanut Sesame Noodles",
        prep_minutes=15,
        servings=2,
        dietary_tags=("vegan", "vegetarian", "dairy-free"),
        allergens=("peanuts", "sesame", "gluten", "soy"),
        ingredients=(
            IngredientSpec(name="wheat noodles", quantity=200.0, unit="g"),
            IngredientSpec(name="peanut butter", quantity=3.0, unit="tbsp"),
            IngredientSpec(name="soy sauce", quantity=2.0, unit="tbsp"),
            IngredientSpec(name="carrots", quantity=150.0, unit="g"),
            IngredientSpec(name="scallions", quantity=1.0, unit="bunch"),
        ),
    ),
    Recipe(
        id="tofu-broccoli-stirfry",
        title="Garlic Tofu & Broccoli Stir-Fry",
        prep_minutes=20,
        servings=2,
        dietary_tags=("vegan", "vegetarian", "dairy-free", "high-protein", "low-carb"),
        allergens=("soy",),
        ingredients=(
            IngredientSpec(name="firm tofu", quantity=300.0, unit="g"),
            IngredientSpec(name="broccoli", quantity=250.0, unit="g"),
            IngredientSpec(name="soy sauce", quantity=2.0, unit="tbsp"),
            IngredientSpec(name="garlic", quantity=3.0, unit="clove"),
            IngredientSpec(name="brown rice", quantity=150.0, unit="g"),
        ),
    ),
    Recipe(
        id="lemon-herb-chicken-skillet",
        title="Lemon Herb Chicken & Zucchini Skillet",
        prep_minutes=25,
        servings=2,
        dietary_tags=("gluten-free", "dairy-free", "high-protein", "low-carb", "mediterranean"),
        allergens=(),
        ingredients=(
            IngredientSpec(name="chicken breast", quantity=400.0, unit="g"),
            IngredientSpec(name="zucchini", quantity=2.0, unit="count"),
            IngredientSpec(name="olive oil", quantity=2.0, unit="tbsp"),
            IngredientSpec(name="lemon", quantity=1.0, unit="count"),
            IngredientSpec(name="garlic", quantity=2.0, unit="clove"),
        ),
    ),
    Recipe(
        id="greek-feta-omelette",
        title="Spinach & Feta Mediterranean Omelette",
        prep_minutes=12,
        servings=2,
        dietary_tags=("vegetarian", "gluten-free", "high-protein", "low-carb", "mediterranean"),
        allergens=("eggs", "dairy"),
        ingredients=(
            IngredientSpec(name="eggs", quantity=4.0, unit="count"),
            IngredientSpec(name="feta cheese", quantity=80.0, unit="g"),
            IngredientSpec(name="spinach", quantity=100.0, unit="g"),
            IngredientSpec(name="cherry tomatoes", quantity=100.0, unit="g"),
            IngredientSpec(name="olive oil", quantity=1.0, unit="tbsp"),
        ),
    ),
    Recipe(
        id="garlic-shrimp-zoodles",
        title="Garlic Butter Shrimp & Zucchini",
        prep_minutes=18,
        servings=2,
        dietary_tags=("gluten-free", "high-protein", "low-carb"),
        allergens=("shellfish", "dairy"),
        ingredients=(
            IngredientSpec(name="shrimp", quantity=350.0, unit="g"),
            IngredientSpec(name="zucchini", quantity=2.0, unit="count"),
            IngredientSpec(name="butter", quantity=2.0, unit="tbsp"),
            IngredientSpec(name="garlic", quantity=3.0, unit="clove"),
            IngredientSpec(name="lemon", quantity=1.0, unit="count"),
        ),
    ),
    Recipe(
        id="walnut-pesto-pasta",
        title="Basil Walnut Pesto Pasta",
        prep_minutes=20,
        servings=2,
        dietary_tags=("vegetarian", "mediterranean"),
        allergens=("tree-nuts", "gluten", "dairy"),
        ingredients=(
            IngredientSpec(name="pasta", quantity=220.0, unit="g"),
            IngredientSpec(name="walnuts", quantity=60.0, unit="g"),
            IngredientSpec(name="basil", quantity=1.0, unit="bunch"),
            IngredientSpec(name="parmesan", quantity=50.0, unit="g"),
            IngredientSpec(name="olive oil", quantity=3.0, unit="tbsp"),
        ),
    ),
    Recipe(
        id="lentil-tomato-soup",
        title="Hearty Red Lentil & Tomato Soup",
        prep_minutes=35,
        servings=4,
        dietary_tags=("vegan", "vegetarian", "gluten-free", "dairy-free", "high-protein"),
        allergens=(),
        ingredients=(
            IngredientSpec(name="red lentils", quantity=250.0, unit="g"),
            IngredientSpec(name="crushed tomatoes", quantity=2.0, unit="can"),
            IngredientSpec(name="carrots", quantity=200.0, unit="g"),
            IngredientSpec(name="vegetable broth", quantity=2.0, unit="cup"),
            IngredientSpec(name="garlic", quantity=3.0, unit="clove"),
        ),
    ),
)

_RECIPES_BY_ID: dict[str, Recipe] = {recipe.id: recipe for recipe in RECIPES}

# Unit and synthetic USD unit price for every ingredient referenced in RECIPES.
GROCERY_PRICES: dict[str, tuple[str, float]] = {
    "avocado": ("count", 1.75),
    "basil": ("bunch", 2.50),
    "black beans": ("can", 1.40),
    "broccoli": ("g", 0.008),
    "brown rice": ("g", 0.006),
    "butter": ("tbsp", 0.35),
    "carrots": ("g", 0.004),
    "cherry tomatoes": ("g", 0.015),
    "chicken breast": ("g", 0.018),
    "chickpeas": ("can", 1.50),
    "coconut milk": ("can", 2.40),
    "corn tortillas": ("count", 0.30),
    "crushed tomatoes": ("can", 1.80),
    "cucumber": ("count", 1.10),
    "curry powder": ("tbsp", 0.45),
    "eggs": ("count", 0.40),
    "feta cheese": ("g", 0.03),
    "firm tofu": ("g", 0.01),
    "garlic": ("clove", 0.15),
    "lemon": ("count", 0.75),
    "lentils": ("can", 1.60),
    "lime": ("count", 0.60),
    "olive oil": ("tbsp", 0.40),
    "parmesan": ("g", 0.045),
    "pasta": ("g", 0.007),
    "peanut butter": ("tbsp", 0.35),
    "quinoa": ("g", 0.012),
    "red lentils": ("g", 0.009),
    "scallions": ("bunch", 1.25),
    "shrimp": ("g", 0.035),
    "soy sauce": ("tbsp", 0.20),
    "spinach": ("g", 0.016),
    "sweet potato": ("g", 0.006),
    "vegetable broth": ("cup", 0.90),
    "walnuts": ("g", 0.035),
    "wheat noodles": ("g", 0.009),
    "zucchini": ("count", 1.25),
}


def get_recipe_by_id(recipe_id: str) -> Recipe | None:
    """Return a recipe by exact ID, or None if not found."""
    return _RECIPES_BY_ID.get(recipe_id.strip())


def find_allergen_conflicts(recipe: Recipe, allergens: list[str]) -> list[str]:
    """Return sorted canonical allergen conflicts between a recipe and user allergens."""
    restricted = {canonicalize_allergen(item) for item in allergens if item.strip()}
    recipe_allergens = {canonicalize_allergen(item) for item in recipe.allergens}
    return sorted(restricted & recipe_allergens)
