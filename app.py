"""
Golden Path - Flask app.

Metropolia students describe their dream future in their own words; Golden
Path turns that dream into a concrete, prerequisite-respecting study plan.

AI pipeline (see README):
  LLM engine (DeepSeek / any OpenAI-compatible endpoint, llm.py)
    -> hallucination guard: every course id is validated against the catalog
    -> TF-IDF engine (matcher.py) scores each pick so the UI can show match %
    -> if the LLM is missing, slow or sloppy, the offline engine takes over.

Run:
  python -m venv .venv && .venv/bin/pip install -r requirements.txt
  cp .env.example .env   # optional: add a key to unlock the LLM engine
  .venv/bin/python app.py
"""

import os
import time
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request

import llm
import matcher

# ---------------------------------------------------------------------------
# Setup

BASE_DIR = Path(__file__).resolve().parent


def load_dotenv(path=BASE_DIR / ".env"):
    """Tiny .env loader - keeps secrets out of the repo, zero dependencies."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


load_dotenv()

app = Flask(__name__)

CATALOG = matcher.load_catalog()
COURSES_BY_ID = {c["id"]: c for c in CATALOG["courses"]}
PRIORITY_ORDER = {"core": 0, "recommended": 1, "stretch": 2}

DEMO_DREAM = (
    "I want to build my own AI startup that helps doctors monitor patients "
    "remotely. I am fascinated by machine learning, health data and "
    "entrepreneurship - and I would rather work in a small team than a big "
    "corporation."
)
DEMO_YEAR = 2


# ---------------------------------------------------------------------------
# Pipeline

def _validate_llm_plan(raw, year, eligible_by_id):
    """Ground the LLM output in the eligible catalog. Returns entries or None.

    Unknown course ids are dropped (the model cannot invent studies that do
    not exist); the remaining ids are deduplicated, capped, given real
    catalog metadata and a TF-IDF match score.
    """
    seen = set()
    entries = []
    for item in raw.get("courses", []):
        cid = str(item.get("id", "")).strip()
        if cid not in eligible_by_id or cid in seen:
            continue
        seen.add(cid)
        priority = item.get("priority")
        if priority not in PRIORITY_ORDER:
            priority = "recommended"
        reason = str(item.get("reason", "")).strip()[:400] or (
            eligible_by_id[cid]["outcome"]
        )
        why_now = str(item.get("why_now", "")).strip()[:300]
        entries.append({
            "id": cid,
            "priority": priority,
            "reason": reason,
            "why_now": why_now,
        })
    if len(entries) < 4:
        return None

    # Keep the model's semester plan, but only with valid course ids.
    model_semesters = []
    placed = set()
    for block in raw.get("semesters", []):
        ids = [i for i in block.get("courses", []) if i in seen]
        period = str(block.get("period", "")).strip()
        if ids and period:
            model_semesters.append({
                "period": period,
                "focus": str(block.get("focus", ""))[:200],
                "courses": [i for i in ids if not (i in placed or placed.add(i))],
            })
    placed_any = {cid for block in model_semesters for cid in block["courses"]}

    # Anything the model chose but never scheduled: place it ourselves.
    leftovers = [e["id"] for e in entries if e["id"] not in placed_any]
    if leftovers or not model_semesters:
        fallback_placement = matcher.assign_semesters(
            [e["id"] for e in entries], year, eligible_by_id
        )
        for cid, sem in fallback_placement.items():
            if cid in leftovers:
                model_semesters.append({
                    "period": sem,
                    "focus": "",
                    "courses": [cid],
                })

    semesters = sorted(
        model_semesters,
        key=lambda b: matcher.period_year(b["period"]) * 2
        + (1 if "Spring" in b["period"] else 0),
    )

    return {
        "dream_summary": str(raw.get("dream_summary", "")).strip()[:400],
        "goals": [
            {
                "label": str(g.get("label", ""))[:80],
                "source": str(g.get("source", ""))[:120],
            }
            for g in raw.get("goals", [])[:5] if g.get("label")
        ],
        "tracks": [
            {
                "name": str(t.get("name", ""))[:80],
                "fit": max(0, min(100, int(t.get("fit", 50)))),
                "why": str(t.get("why", ""))[:240],
            }
            for t in raw.get("tracks", [])[:3] if t.get("name")
        ],
        "courses": entries,
        "semesters": [b for b in semesters if b["courses"]],
        "gaps": [str(g)[:300] for g in raw.get("gaps", [])[:3] if g],
        "careers": [
            {
                "title": str(c.get("title", ""))[:80],
                "path": str(c.get("path", ""))[:240],
            }
            for c in raw.get("careers", [])[:3] if c.get("title")
        ],
    }


def _attach_catalog_data(entries, dream, eligible_by_id):
    """Add real catalog metadata + TF-IDF match % to each chosen course."""
    if not entries:
        return []
    scores = matcher.score_courses(dream, list(eligible_by_id.values()))
    chosen_scores = [scores.get(e["id"], 0.0) for e in entries]
    smin = min(chosen_scores)
    smax = max(chosen_scores)
    span = (smax - smin) or 1.0

    out = []
    for entry in entries:
        course = eligible_by_id[entry["id"]]
        pct = 45 + int(round(53 * (scores.get(entry["id"], 0.0) - smin) / span))
        out.append({
            **entry,
            "name": course["name"],
            "program": course["program"],
            "ects": course["ects"],
            "period": course["period"],
            "prereqs": course["prereqs"],
            "tags": course["tags"],
            "match": max(45, min(98, pct)),
        })
    return out


def _excluded_notes(dream, language, eligible_by_id):
    """When a well-matching course is filtered out by the language
    preference, say so in the gaps instead of hiding it silently."""
    if language == "any":
        return []
    scores = matcher.score_courses(dream, CATALOG["courses"])
    excluded = [
        (cid, score) for cid, score in scores.items()
        if cid not in eligible_by_id and score >= 0.12
    ]
    excluded.sort(key=lambda pair: -pair[1])
    taught_as = {"fi": "Finnish", "en": "English", "fi+en": "Finnish and English"}
    notes = []
    for cid, _score in excluded[:3]:
        course = COURSES_BY_ID[cid]
        taught = taught_as.get(course.get("language", "en"), course.get("language"))
        notes.append(
            f"{course['name']} would fit your dream, but this sample "
            f"catalog lists it as taught in {taught} - check Peppi for a "
            f"group that works for you, or ask your tutor for an alternative."
        )
    return notes


def build_plan(dream, year, credits=None, language="any"):
    """The full pipeline. Always answers - engine field says who did it.

    The language preference filters the catalog BEFORE either engine sees
    it: the LLM can only recommend courses the student can actually attend,
    and the offline engine scores the same eligible set.
    """
    eligible = [
        c for c in CATALOG["courses"] if matcher.language_ok(c, language)
    ]
    eligible_by_id = {c["id"]: c for c in eligible}
    eligible_catalog = {**CATALOG, "courses": eligible}

    result = {
        "engine": "offline",
        "model": None,
        "elapsed_ms": 0,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    started = time.time()

    if llm.available():
        try:
            raw, model, llm_ms = llm.llm_plan(
                dream, year, credits, eligible_catalog, language=language
            )
            validated = _validate_llm_plan(raw, year, eligible_by_id)
            if validated:
                result.update(validated)
                result["engine"] = "llm"
                result["model"] = model
                result["elapsed_ms"] = llm_ms
        except llm.LLMError as err:
            app.logger.warning("LLM engine failed, using offline engine: %s", err)

    if result["engine"] == "offline":
        result.update(
            matcher.offline_plan(dream, year, credits, language, CATALOG)
        )
        result["elapsed_ms"] = int((time.time() - started) * 1000)

    result["courses"] = _attach_catalog_data(
        result.get("courses", []), dream, eligible_by_id
    )
    result["gaps"] = (result.get("gaps", [])
                      + _excluded_notes(dream, language, eligible_by_id))[:4]
    result["input"] = {
        "dream": dream,
        "year": year,
        "credits": credits,
        "language": language,
        "language_label": LANGUAGE_NOTE[language],
    }
    result["catalog_size"] = len(CATALOG["courses"])
    result["eligible_size"] = len(eligible)
    return result


def _clean_input(payload):
    dream = str(payload.get("dream", "")).strip()
    if not dream:
        return None, None, None, None, "Tell us your dream first - even one sentence works."
    if len(dream) > 4000:
        dream = dream[:4000]
    try:
        year = max(1, min(4, int(payload.get("year", 2))))
    except (TypeError, ValueError):
        year = 2
    credits = payload.get("credits")
    try:
        credits = int(credits) if credits not in (None, "") else None
    except (TypeError, ValueError):
        credits = None
    language = str(payload.get("language", "any")).strip().lower()
    if language not in LANGUAGE_NOTE:
        language = "any"
    return dream, year, credits, language, None


# ---------------------------------------------------------------------------
# Routes

@app.get("/")
def index():
    return render_template("index.html", meta=engine_meta())


@app.get("/api/meta")
def api_meta():
    return jsonify(engine_meta())


@app.post("/api/plan")
def api_plan():
    payload = request.get_json(silent=True) or {}
    dream, year, credits, language, error = _clean_input(payload)
    if error:
        return jsonify({"error": error}), 400
    return jsonify(build_plan(dream, year, credits, language))


# ---------------------------------------------------------------------------
# Demo cache: /demo runs the full pipeline on every visit, which would mean
# one LLM call per page load - and a fresh, different plan every screenshot.
# A tiny TTL cache keeps shared links and screenshots stable for 10 minutes.

LANGUAGE_NOTE = {
    "any": "courses in any language",
    "en": "English-taught courses only",
    "fi": "Finnish-taught courses only",
}

DEMO_TTL_SECONDS = 600
_demo_cache = {}  # (dream, year, language) -> (expires_at, plan)


def demo_plan(dream, year, language):
    key = (dream, year, language)
    now = time.time()
    hit = _demo_cache.get(key)
    if hit and hit[0] > now:
        return hit[1]
    plan = build_plan(dream, year, language=language)
    _demo_cache[key] = (now + DEMO_TTL_SECONDS, plan)
    return plan


@app.get("/demo")
def demo():
    """Server-rendered example plan - linkable, screenshottable, no JS."""
    dream = request.args.get("dream", DEMO_DREAM)
    year = request.args.get("year", DEMO_YEAR, type=int)
    year = max(1, min(4, year))
    language = request.args.get("lang", "any")
    if language not in LANGUAGE_NOTE:
        language = "any"
    return render_template(
        "demo.html",
        plan=demo_plan(dream, year, language),
        meta=engine_meta(),
    )


def engine_meta():
    cfg = llm.config()
    return {
        "engine": "llm" if llm.available(cfg) else "offline",
        "model": cfg["model"] if llm.available(cfg) else None,
        "provider": cfg["base_url"].replace("https://", "").split("/")[0],
        "courses": len(CATALOG["courses"]),
        "programs": CATALOG["programs"],
    }


if __name__ == "__main__":
    app.run(debug=True, port=int(os.environ.get("PORT", 5000)))
