import json
import os
import base64
import mimetypes
import requests
from dotenv import load_dotenv
from PIL import Image
from io import BytesIO
from typing import List, Optional
import logging

load_dotenv()
logging.basicConfig(level=logging.INFO)

# Toggle LLM calls via .env (NOURISHBOT_USE_LLM=true)
USE_LLM = os.getenv("NOURISHBOT_USE_LLM", "false").lower() == "true"

try:
    from langchain.tools import tool
except ImportError:
    def tool(*args, **kwargs):
        """Fallback no-op decorator when langchain is not installed."""
        def decorator(func):
            return func
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]
        return decorator

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

try:
    from groq import Groq
except ImportError:
    Groq = None

_gemini_client = None
_groq_client = None


def _get_gemini_client():
    """Lazily initialize the Google GenAI client using GEMINI_API_KEY."""
    global _gemini_client
    if _gemini_client is None:
        if genai is None:
            raise ImportError("google-genai is not installed. Run: pip install google-genai")
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env")
        _gemini_client = genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(timeout=20000),
        )
    return _gemini_client


def _groq_chat_kwargs(model_id: str, max_tokens: int) -> dict:
    """Build Groq completion kwargs, keeping reasoning models from starving content."""
    kwargs = {"model": model_id, "max_tokens": max_tokens}
    if "gpt-oss" in model_id or "qwen3" in model_id:
        kwargs["reasoning_effort"] = "low"
    return kwargs


def _call_vision_model(prompt: str, raw_bytes: bytes, mime_type: str) -> str:
    """Call configured Gemini vision model with automatic fallback on transient 503/504/429."""
    client = _get_gemini_client()
    primary = os.getenv("GEMINI_VISION_MODEL", "gemini-3.6-flash")
    candidates = []
    for m in [primary, "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.1-flash-lite"]:
        if m and m not in candidates:
            candidates.append(m)

    image_part = genai_types.Part.from_bytes(data=raw_bytes, mime_type=mime_type)
    gen_config = genai_types.GenerateContentConfig(temperature=0.0)
    last_err = None
    for model_id in candidates:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=[prompt, image_part],
                config=gen_config,
            )
            text = (response.text or "").strip()
            if text:
                logging.info("Vision response generated via %s", model_id)
                return text
        except Exception as exc:
            last_err = exc
            err_str = str(exc)
            if any(code in err_str for code in ("503", "504", "429", "UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED")):
                logging.warning("Gemini model %s unavailable (%s); trying fallback...", model_id, err_str[:100])
                continue
            raise

    # Final fallback to Groq vision (qwen/qwen3.8-27b) if GROQ_API_KEY is configured
    if os.getenv("GROQ_API_KEY"):
        logging.warning("Falling back to Groq vision model qwen/qwen3.8-27b")
        groq_client = _get_groq_client()
        b64 = base64.b64encode(raw_bytes).decode("utf-8")
        groq_resp = groq_client.chat.completions.create(
            **_groq_chat_kwargs("qwen/qwen3.8-27b", max_tokens=1024),
            temperature=0.0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    ],
                }
            ],
        )
        return (groq_resp.choices[0].message.content or "").strip()

    raise RuntimeError(f"All vision models failed. Last error: {last_err}")


def _get_groq_client():
    """Lazily initialize the Groq client using GROQ_API_KEY."""
    global _groq_client
    if _groq_client is None:
        if Groq is None:
            raise ImportError("groq is not installed. Run: pip install groq")
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set in .env")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def _load_image_bytes(image_input: str) -> tuple[bytes, str]:
    """Load an image from a URL or local path and return (bytes, mime_type)."""
    if image_input.startswith("http"):
        response = requests.get(image_input, timeout=30)
        response.raise_for_status()
        mime_type = response.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
        return response.content, mime_type

    if not os.path.isfile(image_input):
        raise FileNotFoundError(f"No file found at path: {image_input}")
    with open(image_input, "rb") as file:
        raw = file.read()
    mime_type, _ = mimetypes.guess_type(image_input)
    return raw, mime_type or "image/jpeg"


class ExtractIngredientsTool():
    @tool("Extract ingredients")
    def extract_ingredient(image_input: str):
        """
        Extract ingredients from a food item image.

        :param image_input: The image file path (local) or URL (remote).
        :return: A list of ingredients extracted from the image.
        """
        logging.info("Extracting ingredients from image...")
        raw_bytes, mime_type = _load_image_bytes(image_input)

        if not USE_LLM:
            with Image.open(BytesIO(raw_bytes)) as img:
                _ = img.size
            return "eggs, cheddar cheese, spinach, tomatoes, garlic, olive oil, bell peppers, pasta"

        prompt = (
            "Inspect this image carefully. List ONLY food ingredients that are clearly and directly visible in the image. "
            "Do NOT guess hidden ingredients, do NOT invent items that are not visible, and do NOT list packaging or non-food objects. "
            "If no food or ingredients are clearly visible in the image, respond with ONLY: NO_FOOD_DETECTED. "
            "Otherwise, return ONLY a concise, comma-separated list of visible ingredient names with no extra commentary."
        )
        return _call_vision_model(prompt, raw_bytes, mime_type)


class FilterIngredientsTool:
    @tool("Filter ingredients")
    def filter_ingredients(raw_ingredients: str) -> List[str]:
        """
        Processes the raw ingredient data and filters out non-food items or noise.

        :param raw_ingredients: Raw ingredients as a string.
        :return: A list of cleaned and relevant ingredients.
        """
        if not raw_ingredients or "no_food_detected" in raw_ingredients.lower():
            return []
        cleaned = raw_ingredients.replace("\n", ",")
        ingredients = [ingredient.strip(" .-•*").lower() for ingredient in cleaned.split(',') if ingredient.strip(" .-•*")]
        return ingredients


class DietaryFilterTool:
    @tool("Filter based on dietary restrictions")
    def filter_based_on_restrictions(ingredients: List[str], dietary_restrictions: Optional[str] = None) -> List[str]:
        """
        Uses an LLM model to filter ingredients based on dietary restrictions.

        :param ingredients: List of ingredients.
        :param dietary_restrictions: Dietary restrictions (e.g., vegan, gluten-free). Defaults to None.
        :return: Filtered list of ingredients that comply with the dietary restrictions.
        """
        # If no dietary restrictions are provided, return the original ingredients
        if not dietary_restrictions or not dietary_restrictions.strip():
            return ingredients

        if not USE_LLM:
            restriction = dietary_restrictions.strip().lower()
            non_vegan = {"eggs", "milk", "cheese", "butter", "chicken", "beef", "fish", "honey", "bacon", "ham"}
            non_keto = {"bread", "pasta", "rice", "potatoes", "sugar", "grapes", "pears"}
            if "vegan" in restriction:
                return [i for i in ingredients if not any(w in i.lower() for w in non_vegan)]
            if "keto" in restriction:
                return [i for i in ingredients if not any(w in i.lower() for w in non_keto)]
            return ingredients

        client = _get_groq_client()
        model_id = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

        prompt = f"""You are an AI nutritionist specialized in dietary restrictions.
Given ONLY this exact list of ingredients: {', '.join(ingredients)},
and the dietary restriction: {dietary_restrictions},
remove any ingredient that does not comply with this restriction.
Every item you return MUST come strictly from the input list — do NOT add or invent any new ingredients.
If no ingredients comply, return ONLY: NONE.
Otherwise return ONLY the compliant ingredients as a comma-separated list with no additional commentary."""

        response = client.chat.completions.create(
            **_groq_chat_kwargs(model_id, max_tokens=512),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )

        filtered = (response.choices[0].message.content or "").strip().lower()
        if not filtered or filtered == "none":
            return []
        raw_items = [item.strip(" .-•*") for item in filtered.replace("\n", ",").split(',') if item.strip(" .-•*")]
        # Enforce strict subset of detected ingredients to prevent invented items
        allowed = {ing.lower(): ing for ing in ingredients}
        matched = []
        for item in raw_items:
            if item in allowed and allowed[item] not in matched:
                matched.append(allowed[item])
            else:
                for k, orig in allowed.items():
                    if (item in k or k in item) and orig not in matched:
                        matched.append(orig)
                        break
        return matched


class NutrientAnalysisTool():
    @tool("Analyze nutritional values and calories of the dish from uploaded image")
    def analyze_image(image_input: str):
        """
        Provide a detailed nutrient breakdown and estimate the total calories of all ingredients from the uploaded image.

        :param image_input: The image file path (local) or URL (remote).
        :return: A string with nutrient breakdown (protein, carbs, fat, etc.) and estimated calorie information.
        """
        raw_bytes, mime_type = _load_image_bytes(image_input)

        if not USE_LLM:
            with Image.open(BytesIO(raw_bytes)) as img:
                width, height = img.size
            return (
                f"Placeholder nutritional summary (LLM disabled; image {width}x{height}px verified).\n"
                "Estimated Calories: 450 kcal | Protein: 22g | Carbohydrates: 42g | Fats: 18g."
            )

        # Assistant prompt (aligned with the MD specification + strict visual grounding)
        assistant_prompt = """
            You are an expert nutritionist. Carefully inspect the image before answering.
        If NO recognizable food or beverage is visible in the image, respond with ONLY: NO_FOOD_DETECTED.

        Otherwise, analyze ONLY the food items clearly visible in the image and provide a detailed nutritional assessment using the following format. Do NOT invent hidden ingredients or fabricate exact lab values when uncertain:
        1. **Identification**: List each clearly visible food item, one per line.
        2. **Portion Size & Calorie Estimation**: For each identified food item, give a conservative visual portion estimate and estimated calories (note if portion/oil/sauce is approximate). Use bullet points:
        - **[Food Item]**: [Portion Size], [Number of Calories] calories
        3. **Total Calories**: Provide the sum of the item calories above:
        Total Calories: [Number of Calories]
        4. **Nutrient Breakdown**: Include **Protein**, **Carbohydrates**, **Fats** (consistent with Total Calories using ~4 kcal/g protein, ~4 kcal/g carbs, ~9 kcal/g fat), plus only **Vitamins** and **Minerals** that are genuinely notable in the visible ingredients (omit any unknown ones instead of writing N/A).
        5. **Health Evaluation**: Evaluate the healthiness of the meal in one paragraph, briefly noting any visual uncertainty (e.g., hidden fats/sodium or portion size).
        6. **Disclaimer**: Include the following exact text as a disclaimer:
        The nutritional information and calorie estimates provided are approximate and are based on general food data.
        Actual values may vary depending on factors such as portion size, specific ingredients, preparation methods, and individual variations.
        For precise dietary advice or medical guidance, consult a qualified nutritionist or healthcare provider.
        """
        return _call_vision_model(assistant_prompt, raw_bytes, mime_type)
