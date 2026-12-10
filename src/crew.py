import os
import json
import re
import yaml
from dotenv import load_dotenv
from PIL import Image
from src.tools import (
    ExtractIngredientsTool,
    FilterIngredientsTool,
    DietaryFilterTool,
    NutrientAnalysisTool,
    USE_LLM,
    _get_groq_client,
    _groq_chat_kwargs,
)
from src.models import (
    Recipe,
    RecipeSuggestionOutput,
    VitaminInfo,
    MineralInfo,
    NutrientBreakdown,
    NutrientAnalysisOutput,
)

load_dotenv()


# Lightweight Crew/Agent/Task orchestrator matching the MD structure without heavy CrewAI runtime overhead
class Process:
    sequential = "sequential"


class Agent:
    def __init__(self, **kwargs):
        self.config = kwargs.get("config", {})
        self.tools = kwargs.get("tools", [])
        self.allow_delegation = kwargs.get("allow_delegation", False)
        self.max_iter = kwargs.get("max_iter", 5)
        self.verbose = kwargs.get("verbose", True)


class Task:
    def __init__(self, **kwargs):
        self.description = kwargs.get("description", "")
        self.agent = kwargs.get("agent")
        self.expected_output = kwargs.get("expected_output", "")
        self.output_json = kwargs.get("output_json")
        self.depends_on = kwargs.get("depends_on")
        self.input_data = kwargs.get("input_data")


def CrewBase(cls):
    return cls


def agent(func):
    return func


def task(func):
    return func


def crew(func):
    return func


class _CrewOutput:
    """Mimics CrewAI CrewOutput.to_dict() for seamless app.py integration."""
    def __init__(self, data: dict):
        self._data = data

    def to_dict(self) -> dict:
        return self._data


class Crew:
    def __init__(self, agents, tasks, process=Process.sequential, verbose=True, workflow_handler=None):
        self.agents = agents
        self.tasks = tasks
        self.process = process
        self.verbose = verbose
        self._workflow_handler = workflow_handler

    def kickoff(self, inputs=None):
        if self._workflow_handler is not None:
            return _CrewOutput(self._workflow_handler(inputs or {}))
        return _CrewOutput({})


def _extract_json_text(raw_text: str) -> str:
    """Strip optional markdown code fences before JSON parsing."""
    text = (raw_text or "").strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        return match.group(1).strip()
    return text


def _call_groq_structured(system_prompt: str, user_prompt: str, schema_model, temperature: float = 0.1):
    """Call Groq chat completions with JSON output and validate against a Pydantic model."""
    client = _get_groq_client()
    model_id = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    schema_json = json.dumps(schema_model.model_json_schema(), indent=2)

    full_user_prompt = (
        f"{user_prompt}\n\n"
        f"Respond ONLY with valid JSON matching this JSON Schema:\n{schema_json}"
    )

    response = client.chat.completions.create(
        **_groq_chat_kwargs(model_id, max_tokens=2048),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=temperature,
    )

    raw_content = response.choices[0].message.content or "{}"
    parsed_text = _extract_json_text(raw_content)
    return schema_model.model_validate_json(parsed_text)


def _parse_grams(val: str | None) -> float | None:
    """Extract numeric gram value from a macro string like '29g' or '37.2 g'."""
    if not val:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", str(val))
    return float(m.group(1)) if m else None


def _sanitize_analysis_output(output: NutrientAnalysisOutput) -> NutrientAnalysisOutput:
    """Remove N/A/unknown micronutrient entries and reconcile macro-to-calorie math."""
    unknown_tokens = {"n/a", "na", "unknown", "none", "-", ""}
    output.nutrients.vitamins = [
        v for v in output.nutrients.vitamins
        if v.name.strip().lower() not in unknown_tokens and v.percentage_dv.strip().lower() not in unknown_tokens
    ]
    output.nutrients.minerals = [
        m for m in output.nutrients.minerals
        if m.name.strip().lower() not in unknown_tokens and m.amount.strip().lower() not in unknown_tokens
    ]

    p = _parse_grams(output.nutrients.protein)
    c = _parse_grams(output.nutrients.carbohydrates)
    f = _parse_grams(output.nutrients.fats)
    if p is not None and c is not None and f is not None:
        macro_kcal = round(4 * p + 4 * c + 9 * f)
        if output.estimated_calories and macro_kcal > 0:
            diff_ratio = abs(output.estimated_calories - macro_kcal) / macro_kcal
            if diff_ratio > 0.20:
                note = f" (Note: macronutrient sum is ~{macro_kcal} kcal.)"
                output.health_evaluation = (output.health_evaluation or "").rstrip() + note
    return output


# Get the absolute path to the config directory
CONFIG_DIR = os.path.join(os.path.dirname(__file__), "config")


@CrewBase
class BaseNourishBotCrew:
    agents_config_path = os.path.join(CONFIG_DIR, 'agents.yaml')
    tasks_config_path = os.path.join(CONFIG_DIR, 'tasks.yaml')

    def __init__(self, image_data, dietary_restrictions: str = None):
        self.image_data = image_data
        self.dietary_restrictions = dietary_restrictions

        with open(self.agents_config_path, 'r', encoding='utf-8') as f:
            self.agents_config = yaml.safe_load(f)

        with open(self.tasks_config_path, 'r', encoding='utf-8') as f:
            self.tasks_config = yaml.safe_load(f)

    @agent
    def ingredient_detection_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['ingredient_detection_agent'],
            tools=[
                ExtractIngredientsTool.extract_ingredient,
                FilterIngredientsTool.filter_ingredients
            ],
            allow_delegation=False,
            max_iter=5,
            verbose=True
        )

    @agent
    def dietary_filtering_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['dietary_filtering_agent'],
            tools=[DietaryFilterTool.filter_based_on_restrictions],
            allow_delegation=True,
            max_iter=6,
            verbose=True
        )

    @agent
    def nutrient_analysis_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['nutrient_analysis_agent'],
            tools=[NutrientAnalysisTool.analyze_image],
            allow_delegation=False,
            max_iter=4,
            verbose=True
        )

    @agent
    def recipe_suggestion_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['recipe_suggestion_agent'],
            allow_delegation=False,
            verbose=True
        )

    @task
    def ingredient_detection_task(self) -> Task:
        task_config = self.tasks_config['ingredient_detection_task']

        return Task(
            description=task_config['description'],
            agent=self.ingredient_detection_agent(),
            expected_output=task_config['expected_output']
        )

    @task
    def dietary_filtering_task(self) -> Task:
        task_config = self.tasks_config['dietary_filtering_task']

        return Task(
            description=task_config['description'],
            agent=self.dietary_filtering_agent(),
            depends_on=['ingredient_detection_task'],
            input_data=lambda outputs: {
                'ingredients': outputs['ingredient_detection_task'],
                'dietary_restrictions': self.dietary_restrictions
            },
            expected_output=task_config['expected_output']
        )

    @task
    def nutrient_analysis_task(self) -> Task:
        task_config = self.tasks_config['nutrient_analysis_task']

        return Task(
            description=task_config['description'],
            agent=self.nutrient_analysis_agent(),
            expected_output=task_config['expected_output'],
            output_json=NutrientAnalysisOutput
        )

    @task
    def recipe_suggestion_task(self) -> Task:
        task_config = self.tasks_config['recipe_suggestion_task']

        return Task(
            description=task_config['description'],
            agent=self.recipe_suggestion_agent(),
            depends_on=['dietary_filtering_task'],
            input_data=lambda outputs: {
                'filtered_ingredients': outputs['dietary_filtering_task']
            },
            expected_output=task_config['expected_output'],
            output_json=RecipeSuggestionOutput
        )


@CrewBase
class NourishBotRecipeCrew(BaseNourishBotCrew):

    def _run_recipe_workflow(self, inputs: dict) -> dict:
        """Execute sequential Recipe Workflow: Vision extraction -> Dietary filter -> Recipe JSON."""
        image_path = inputs.get('uploaded_image') or self.image_data
        restriction = (inputs.get('dietary_restrictions') or self.dietary_restrictions or "").strip()

        # Step 1: Ingredient detection (Gemini Vision when USE_LLM=True)
        raw_ingredients = getattr(ExtractIngredientsTool.extract_ingredient, "func", ExtractIngredientsTool.extract_ingredient)(image_path)
        cleaned = getattr(FilterIngredientsTool.filter_ingredients, "func", FilterIngredientsTool.filter_ingredients)(raw_ingredients)

        # Step 2: Dietary filtering (Groq when USE_LLM=True and restriction provided)
        if not cleaned:
            return {
                "recipes": [],
                "detected_ingredients": [],
                "filtered_ingredients": [],
                "notice": "No recognizable food ingredients were detected in the uploaded image.",
            }

        filtered = getattr(DietaryFilterTool.filter_based_on_restrictions, "func", DietaryFilterTool.filter_based_on_restrictions)(cleaned, restriction or None)

        if not filtered:
            return {
                "recipes": [],
                "detected_ingredients": cleaned,
                "filtered_ingredients": [],
                "notice": f"No detected ingredients matched the dietary restriction '{restriction}'.",
            }

        if not USE_LLM:
            with Image.open(image_path) as img:
                width, height = img.size
            diet_label = f" ({restriction})" if restriction else ""
            note_prefix = (
                f"[UI Preview Mode — LLMs are currently disabled; verified uploaded image {width}x{height}px]\n\n"
            )
            output = RecipeSuggestionOutput(
                recipes=[
                    Recipe(
                        title=f"Garden Skillet Bowl{diet_label}",
                        ingredients=filtered + ["sea salt", "black pepper"],
                        instructions=(
                            f"{note_prefix}"
                            "1. Wash and chop the fresh produce into bite-sized pieces.\n"
                            "2. Warm olive oil in a skillet over medium heat and sauté garlic for 1 minute.\n"
                            "3. Add the remaining ingredients, season to taste, and cook for 8–10 minutes until tender."
                        ),
                        calorie_estimate=380,
                    ),
                    Recipe(
                        title=f"Quick Fresh Herb Sauté{diet_label}",
                        ingredients=filtered[:4] + ["lemon juice", "fresh herbs"],
                        instructions=(
                            f"{note_prefix}"
                            "1. Toss the prepped ingredients together in a heated pan with a drizzle of oil.\n"
                            "2. Stir-fry for 5–7 minutes, finish with fresh lemon juice and herbs, and serve warm."
                        ),
                        calorie_estimate=310,
                    ),
                ]
            )
            result = output.model_dump()
            result["detected_ingredients"] = cleaned
            result["filtered_ingredients"] = filtered
            return result

        # Step 3: Recipe generation via Groq using YAML agent & task prompts
        agent_cfg = self.agents_config['recipe_suggestion_agent']
        task_cfg = self.tasks_config['recipe_suggestion_task']
        diet_display = restriction if restriction else "none specified"

        system_prompt = (
            f"Role: {agent_cfg['role']}\n"
            f"Goal: {agent_cfg['goal'].replace('{dietary_restrictions}', diet_display)}\n"
            f"Backstory: {agent_cfg['backstory']}"
        )
        user_prompt = (
            f"Task: {task_cfg['description']}\n"
            f"Available filtered ingredients detected from the user's photo: {', '.join(filtered)}\n"
            f"Dietary restrictions: {diet_display}\n"
            f"STRICT GROUNDING RULES:\n"
            f"1. Build 2 practical recipes using ONLY the detected ingredients listed above "
            f"(plus optional basic seasonings/water/cooking oil only if needed — mark any optional pantry staple clearly as '(pantry, optional)').\n"
            f"2. Do NOT invent major missing ingredients (such as bananas, milk, bread, meat, or nuts) that were NOT detected.\n"
            f"3. Every recipe must strictly comply with the dietary restrictions ({diet_display}) and include an integer calorie_estimate per serving."
        )
        output = _call_groq_structured(system_prompt, user_prompt, RecipeSuggestionOutput, temperature=0.2)
        result = output.model_dump()
        result["detected_ingredients"] = cleaned
        result["filtered_ingredients"] = filtered
        return result

    @crew
    def crew(self) -> Crew:
        tasks = [
            self.ingredient_detection_task(),
            self.dietary_filtering_task(),
            self.recipe_suggestion_task()
        ]

        agents = [
            self.ingredient_detection_agent(),
            self.dietary_filtering_agent(),
            self.recipe_suggestion_agent()
        ]

        return Crew(
            agents=agents,
            tasks=tasks,
            process=Process.sequential,
            verbose=True,
            workflow_handler=self._run_recipe_workflow,
        )


@CrewBase
class NourishBotAnalysisCrew(BaseNourishBotCrew):

    def _run_analysis_workflow(self, inputs: dict) -> dict:
        """Execute Analysis Workflow: Gemini Vision nutrient assessment -> Groq Pydantic JSON."""
        image_path = inputs.get('uploaded_image') or self.image_data

        # Step 1: Vision nutrient analysis (Gemini Vision when USE_LLM=True)
        vision_report = getattr(NutrientAnalysisTool.analyze_image, "func", NutrientAnalysisTool.analyze_image)(image_path)

        if "no_food_detected" in vision_report.lower():
            return NutrientAnalysisOutput(
                dish="No recognizable food detected",
                portion_size="N/A",
                estimated_calories=None,
                nutrients=NutrientBreakdown(),
                health_evaluation=(
                    "No recognizable food or beverage was found in the uploaded image. "
                    "Please upload a clearer photo of a dish or meal."
                ),
            ).model_dump()

        if not USE_LLM:
            with Image.open(image_path) as img:
                width, height = img.size
            output = NutrientAnalysisOutput(
                dish=f"Sample Analyzed Meal (UI Preview — {width}x{height}px)",
                portion_size="1 serving (approx. 350g)",
                estimated_calories=450,
                nutrients=NutrientBreakdown(
                    protein="22g",
                    carbohydrates="42g",
                    fats="18g",
                    vitamins=[
                        VitaminInfo(name="Vitamin A", percentage_dv="25%"),
                        VitaminInfo(name="Vitamin C", percentage_dv="30%"),
                    ],
                    minerals=[
                        MineralInfo(name="Iron", amount="2.8mg"),
                        MineralInfo(name="Calcium", amount="120mg"),
                    ],
                ),
                health_evaluation=(
                    "UI Preview Mode: LLMs are currently set aside, so these nutritional values are sample "
                    "placeholder data verifying the Gradio analysis pipeline and Pydantic output formatting. "
                    "Connect an LLM later for real image-based nutrient estimation."
                ),
            )
            return output.model_dump()

        # Step 2: Structure vision analysis into NutrientAnalysisOutput via Groq
        agent_cfg = self.agents_config['nutrient_analysis_agent']
        task_cfg = self.tasks_config['nutrient_analysis_task']

        system_prompt = (
            f"Role: {agent_cfg['role']}\n"
            f"Goal: {agent_cfg['goal']}\n"
            f"Backstory: {agent_cfg['backstory']}"
        )
        user_prompt = (
            f"Task: {task_cfg['description']}\n"
            f"Convert ONLY the facts present in the following visual nutritional assessment into structured JSON "
            f"(do NOT invent missing vitamins/minerals or output 'N/A' entries — omit unknown micronutrients):\n\n"
            f"{vision_report}\n\n"
            f"Include dish name, portion_size, integer estimated_calories, nutrients "
            f"(protein, carbohydrates, fats, vitamins with name and percentage_dv, minerals with name and amount), "
            f"and a concise health_evaluation paragraph noting that estimates are approximate."
        )
        output = _call_groq_structured(system_prompt, user_prompt, NutrientAnalysisOutput, temperature=0.0)
        output = _sanitize_analysis_output(output)
        return output.model_dump()

    @crew
    def crew(self) -> Crew:
        tasks = [
            self.nutrient_analysis_task(),
        ]

        agents = [
            self.nutrient_analysis_agent(),
        ]

        return Crew(
            agents=agents,
            tasks=tasks,
            process=Process.sequential,
            verbose=True,
            workflow_handler=self._run_analysis_workflow,
        )
