"""
Golden Path - LLM engine.

Talks to any OpenAI-compatible chat-completions endpoint (default: DeepSeek).
The prompt is strict about two things:

  1. only recommend course ids that exist in the provided catalog,
  2. be honest - if the dream needs skills the catalog lacks, list them
     as gaps instead of inventing courses.

The caller (app.py) still validates everything the model returns;
unknown course ids are dropped before anything reaches the user.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request


class LLMError(Exception):
    """Raised when the provider call fails or returns unusable output."""


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
TIMEOUT_SECONDS = 45
MAX_TOKENS = 3000
TEMPERATURE = 0.4

SYSTEM_PROMPT = """You are Golden Path, an AI study advisor inside a Metropolia
University of Applied Sciences planning tool. A student describes their dream
future in their own words. Your job is to translate that dream into a concrete,
prerequisite-respecting study plan built ONLY from the provided course catalog.

Rules:
1. Recommend only course ids that exist in the catalog. Never invent courses
   or ids. If the dream needs skills the catalog lacks, say so in "gaps" -
   honesty beats flattery.
2. Choose 6 to 10 courses total. Foundational courses come first, advanced
   and specialised courses in later periods.
3. Order the plan chronologically starting from the student's current year.
   A course must appear in a period AFTER all of its listed prerequisites.
   Never exceed 3 courses per period.
4. Write reasons that quote or echo the student's own words, and explain what
   the course contributes to their dream. Keep each reason under 240
   characters. No emojis.
5. Respond with ONLY valid JSON, no markdown fences.

JSON schema:
{
  "dream_summary": string,
  "goals":  [{"label": string, "source": string}],
  "tracks": [{"name": string, "fit": int, "why": string}],
  "courses": [{"id": string, "priority": "core"|"recommended"|"stretch",
               "reason": string, "why_now": string}],
  "semesters": [{"period": string, "focus": string, "courses": [string]}],
  "gaps": [string],
  "careers": [{"title": string, "path": string}]
}

- dream_summary: one sentence, echo their dream back warmly and concretely.
- goals: 3-5 extracted goals; source quotes the student's own words.
- tracks: 1-3 best-fitting Metropolia programs from the catalog, fit 0-100.
- semesters: 3-5 periods like "Y3 Autumn", chronological, ids from courses.
- gaps: skills the dream needs that this catalog lacks, [] if none.
- careers: 2-3 realistic career paths (title + one-line path)."""


def config():
    """Read engine config from the environment (never from the repo)."""
    api_key = (
        os.environ.get("LLM_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    return {
        "api_key": api_key,
        "base_url": (os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/"),
        "model": os.environ.get("LLM_MODEL") or DEFAULT_MODEL,
    }


def available(cfg=None):
    return bool((cfg or config())["api_key"])


def catalog_text(catalog):
    """One compact line per course - keeps the prompt small and readable."""
    lines = []
    for c in catalog["courses"]:
        prereq = f"prereq: {', '.join(c['prereqs'])}" if c["prereqs"] else "prereq: none"
        tags = ", ".join(c["tags"])
        lines.append(
            f"{c['id']} | {c['name']} | {c['ects']} ECTS | {c['period']} | "
            f"{prereq} | tags: {tags} | {c['outcome']}"
        )
    return "\n".join(lines)


def build_messages(dream, year, credits, catalog, language="any"):
    profile = f"Current year of study: {year}"
    if credits:
        profile += f"\nECTS completed so far: {credits}"
    lang_note = {
        "any": "The student can study in Finnish or English.",
        "en": "The student needs ENGLISH-taught courses. The catalog below "
              "is already filtered to exactly those - plan with what is "
              "given and never mention courses outside it.",
        "fi": "The student needs FINNISH-taught courses. The catalog below "
              "is already filtered to exactly those - plan with what is "
              "given and never mention courses outside it.",
    }[language]
    user_prompt = (
        "STUDENT LANGUAGE:\n"
        f"{lang_note}\n\n"
        "COURSE CATALOG (the only courses you may recommend):\n"
        f"{catalog_text(catalog)}\n\n"
        f"STUDENT PROFILE:\n{profile}\n\n"
        "STUDENT'S DREAM (their own words):\n"
        f"\"\"\"\n{dream}\n\"\"\"\n\n"
        "Translate this dream into their golden path. Respond with only the "
        "JSON object."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _post_chat(cfg, messages, use_json_mode):
    url = f"{cfg['base_url']}/chat/completions"
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['api_key']}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "replace")[:300]
        # Some providers reject response_format - retry without it.
        if use_json_mode and err.code == 400 and "response_format" in detail:
            return _post_chat(cfg, messages, use_json_mode=False)
        raise LLMError(f"HTTP {err.code} from provider: {detail}") from err
    except (urllib.error.URLError, TimeoutError) as err:
        raise LLMError(f"could not reach provider: {err}") from err

    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as err:
        raise LLMError(f"unexpected provider response: {body}") from err


def extract_json(text):
    """Parse the model output, tolerating markdown fences."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError as err:
                raise LLMError(f"model returned invalid JSON: {err}") from err
    raise LLMError("model returned no JSON object")


def llm_plan(dream, year, credits, catalog, cfg=None, language="any"):
    """Run the full LLM round-trip. Returns (plan_dict, model_name, ms)."""
    cfg = cfg or config()
    if not cfg["api_key"]:
        raise LLMError("no API key configured")

    messages = build_messages(dream, year, credits, catalog, language)
    started = time.time()
    content = _post_chat(cfg, messages, use_json_mode=True)
    plan = extract_json(content)
    elapsed_ms = int((time.time() - started) * 1000)

    if not isinstance(plan, dict) or not isinstance(plan.get("courses"), list):
        raise LLMError("model response missing a courses list")
    return plan, cfg["model"], elapsed_ms
