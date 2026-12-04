"""
Golden Path - offline matching engine.

Deterministic fallback that needs no API key:
  dream text -> phrase/synonym expansion -> TF-IDF cosine scoring over the
  course catalog -> prerequisite-aware semester assignment -> template
  explanations.

The LLM engine (llm.py) produces the same result shape, so the frontend
never knows which engine answered.
"""

import json
import math
import re
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parent / "data" / "courses.json"

MAX_COURSES = 9      # how many courses a plan recommends
PERIOD_CAP = 3       # max courses per semester
PLAN_HORIZON = 4     # semesters ahead (minimum; plans run to year 4 Spring)
NO_MATCH_FLOOR = 0.15  # below this best TF-IDF score, we refuse to guess
RAW_TOKEN_WEIGHT = 0.4  # raw dream words score weaker than mapped concepts

# ---------------------------------------------------------------------------
# Vocabulary: how dream words map to catalog concepts.

# Multi-word phrases are matched against the raw lowercased dream.
PHRASES = {
    "machine learning": ["machine-learning", "data", "python"],
    "artificial intelligence": ["ai", "machine-learning", "ethics"],
    "data science": ["data", "analytics", "statistics"],
    "deep learning": ["deep-learning", "neural-networks", "pytorch"],
    "generative ai": ["genai", "llm", "rag", "agents"],
    "large language model": ["llm", "genai", "api"],
    "neural network": ["deep-learning", "neural-networks", "pytorch"],
    "smart home": ["iot", "sensors", "automation", "embedded"],
    "self driving": ["robotics", "sensors", "control", "ai"],
    "self-driving": ["robotics", "sensors", "control", "ai"],
    "autonomous": ["robotics", "sensors", "control", "ai"],
    "ethical hacking": ["pentesting", "hacking", "owasp", "security"],
    "cyber security": ["security", "threats", "cryptography"],
    "cybersecurity": ["security", "threats", "cryptography"],
    "data analyst": ["analytics", "data", "dashboards", "sql"],
    "web service": ["api", "rest", "backend", "flask"],
    "video game": ["games", "unity", "3d", "graphics"],
    "game development": ["games", "unity", "3d", "graphics"],
    "health tech": ["health", "privacy", "wearables", "data"],
    "health technology": ["health", "privacy", "wearables", "data"],
    "project management": ["product", "roadmap", "agile", "teamwork"],
    "my own company": ["startup", "entrepreneurship", "business", "product"],
    "tech startup": ["startup", "entrepreneurship", "business", "product"],
    "digital marketing": ["marketing", "growth", "seo", "brand"],
    "exchange studies": [],
}

# Single tokens are matched after tokenization.
SYNONYMS = {
    "startup": ["startup", "entrepreneurship", "business", "product", "pitch"],
    "startups": ["startup", "entrepreneurship", "business", "product"],
    "entrepreneur": ["startup", "entrepreneurship", "business"],
    "entrepreneurship": ["startup", "entrepreneurship", "business"],
    "founder": ["startup", "entrepreneurship", "product"],
    "business": ["business", "strategy", "finance"],
    "ai": ["ai", "machine-learning", "data"],
    "robot": ["robotics", "sensors", "control"],
    "robots": ["robotics", "sensors", "control"],
    "robotics": ["robotics", "sensors", "control"],
    "chatgpt": ["llm", "genai", "rag"],
    "gpt": ["llm", "genai"],
    "llm": ["llm", "genai"],
    "llms": ["llm", "genai"],
    "prompt": ["prompt-engineering", "llm"],
    "doctor": ["health", "privacy", "data"],
    "doctors": ["health", "privacy", "data"],
    "hospital": ["health", "privacy", "data"],
    "hospitals": ["health", "privacy", "data"],
    "health": ["health", "privacy", "wearables"],
    "healthcare": ["health", "privacy", "wearables"],
    "medicine": ["health", "medical"],
    "medical": ["health", "medical"],
    "nurse": ["health", "wellbeing"],
    "patient": ["health", "privacy"],
    "patients": ["health", "privacy"],
    "clinic": ["health", "privacy"],
    "hacker": ["hacking", "pentesting", "security"],
    "hack": ["hacking", "security"],
    "hacking": ["hacking", "pentesting", "owasp"],
    "cyber": ["security", "threats"],
    "security": ["security", "threats", "cryptography"],
    "game": ["games", "unity", "3d"],
    "games": ["games", "unity", "3d", "graphics"],
    "gaming": ["games", "unity", "graphics"],
    "data": ["data", "sql", "analytics"],
    "analyst": ["analytics", "data", "dashboards"],
    "analytics": ["analytics", "data", "dashboards"],
    "database": ["databases", "sql", "data"],
    "databases": ["databases", "sql", "data"],
    "website": ["web", "frontend", "javascript"],
    "websites": ["web", "frontend", "javascript"],
    "web": ["web", "frontend", "javascript"],
    "app": ["mobile", "web", "frontend"],
    "apps": ["mobile", "web", "frontend"],
    "application": ["web", "mobile", "frontend"],
    "applications": ["web", "mobile", "frontend"],
    "phone": ["mobile", "android", "apps"],
    "mobile": ["mobile", "android", "react-native"],
    "cloud": ["devops", "docker", "aws", "infrastructure"],
    "server": ["server", "linux", "backend"],
    "servers": ["server", "linux", "backend"],
    "devops": ["devops", "docker", "ci-cd"],
    "linux": ["linux", "shell", "systems"],
    "unix": ["linux", "shell", "systems"],
    "freelance": ["career", "branding", "business"],
    "freelancer": ["career", "branding", "business"],
    "design": ["ux", "design", "usability"],
    "designer": ["ux", "design", "usability"],
    "ui": ["ui", "ux", "frontend"],
    "ux": ["ux", "design", "usability"],
    "finance": ["finance", "business", "data"],
    "fintech": ["finance", "business", "data", "security"],
    "bank": ["finance", "security", "data"],
    "banking": ["finance", "security", "data"],
    "climate": ["sustainability", "green-it", "climate"],
    "green": ["sustainability", "green-it"],
    "sustainable": ["sustainability", "green-it"],
    "sustainability": ["sustainability", "green-it", "ethics"],
    "finnish": ["finnish", "working-life", "language"],
    "finland": ["finnish", "working-life", "culture"],
    "research": ["research", "statistics", "data"],
    "scientist": ["research", "statistics", "data"],
    "team": ["teamwork", "agile", "project"],
    "manager": ["product", "roadmap", "agile"],
    "marketing": ["marketing", "growth", "brand"],
    "storytelling": ["storytelling", "games"],
    "graphics": ["graphics", "3d"],
    "iot": ["iot", "sensors", "embedded"],
    "sensors": ["sensors", "iot", "embedded"],
    "wearables": ["wearables", "health", "iot"],
    "teach": ["career", "communication"],
    "music": ["audio", "storytelling"],
    "psychology": ["ux", "research", "people"],
}

# Concepts that keep their human-readable label for goal chips.
CONCEPT_LABELS = {
    "machine-learning": "machine learning",
    "genai": "generative AI",
    "llm": "LLM applications",
    "startup": "entrepreneurship",
    "security": "security",
    "health": "health tech",
    "games": "game development",
    "data": "working with data",
    "web": "web development",
    "robotics": "robotics",
    "iot": "IoT and sensors",
    "ux": "UX and design",
    "devops": "cloud and DevOps",
    "business": "business skills",
    "analytics": "analytics",
    "mobile": "mobile apps",
    "sustainability": "sustainability",
    "finnish": "Finnish working life",
}

# Concept sets -> suggested careers (used by the offline engine).
CAREER_MAP = [
    ({"llm", "genai", "prompt-engineering"}, {
        "title": "AI application engineer",
        "path": "Combine APIs and RAG pipelines into products people trust.",
    }),
    ({"startup", "entrepreneurship", "pitch"}, {
        "title": "Technical founder",
        "path": "Build the MVP yourself, then hire the people you met at demo day.",
    }),
    ({"security", "hacking", "pentesting", "threats"}, {
        "title": "Security consultant",
        "path": "Break systems legally, then tell everyone how to fix them.",
    }),
    ({"games", "unity", "3d"}, {
        "title": "Gameplay programmer",
        "path": "Small studio first: broad skills beat narrow specialisation.",
    }),
    ({"data", "analytics", "dashboards", "sql"}, {
        "title": "Data analyst",
        "path": "Every organisation is drowning in data it cannot read.",
    }),
    ({"web", "frontend", "react"}, {
        "title": "Full-stack developer",
        "path": "The safest first job in tech - and a strong freelance base.",
    }),
    ({"iot", "sensors", "embedded"}, {
        "title": "IoT engineer",
        "path": "Smart buildings, factories and homes all need connecting.",
    }),
    ({"health", "medical", "wearables"}, {
        "title": "Health-tech product engineer",
        "path": "A field where good code measurably helps people.",
    }),
    ({"ux", "design", "usability"}, {
        "title": "Product designer / design engineer",
        "path": "Rare and valuable: someone who can design and build.",
    }),
    ({"robotics", "control", "sensors"}, {
        "title": "Robotics engineer",
        "path": "Finland quietly builds a lot of automation.",
    }),
]

TOKEN_RE = re.compile(r"[a-zåäö0-9]+")

# Words too common to carry a dream. Raw dream tokens that are stopwords
# never become "concepts" (they still feed the TF-IDF query, just weakly).
STOPWORDS = {
    "about", "after", "again", "all", "also", "always", "any", "are", "been",
    "being", "both", "build", "building", "but", "can", "could", "did",
    "does", "doing", "done", "down", "each", "even", "few", "for", "from",
    "further", "get", "getting", "give", "go", "going", "got", "had", "has",
    "have", "having", "help", "helping", "helps", "here", "him", "his",
    "into", "just", "know", "like", "made", "make", "makes", "making", "may",
    "may", "might", "more", "most", "much", "must", "my", "myself", "never",
    "not", "now", "off", "once", "only", "other", "our", "ours", "out",
    "over", "own", "really", "same", "shall", "should", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "thing", "things", "this", "those", "through", "too", "under", "until",
    "use", "used", "using", "uses", "very", "want", "wanting", "wants",
    "was", "well", "were", "what", "when", "where", "which", "while", "who",
    "why", "will", "with", "without", "work", "working", "works", "would",
    "your", "yours", "and", "the", "for", "you", "yourself",
}


# ---------------------------------------------------------------------------
# Catalog helpers

def load_catalog(path=CATALOG_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def period_year(period):
    m = re.match(r"Y(\d+)", period)
    return int(m.group(1)) if m else 1


def period_is_flexible(period):
    return "Any" in period


def period_term(period):
    return period.split()[-1]


def semester_list(start_year):
    """Every semester from the student's current year up to year 4 Spring."""
    total = max(2, min(8, (5 - start_year) * 2))
    out = []
    for offset in range(total):
        year = start_year + offset // 2
        term = "Autumn" if offset % 2 == 0 else "Spring"
        out.append(f"Y{year} {term}")
    return out


def allowed_semester_indices(course, start_year, semesters):
    """Where in the plan a course may land, based on its catalog period."""
    cyear = period_year(course["period"])
    flexible = period_is_flexible(course["period"])
    term = period_term(course["period"]) if not flexible else None
    out = []
    for idx, sem in enumerate(semesters):
        if period_year(sem) < cyear:
            continue
        if term is not None and period_term(sem) != term:
            continue
        out.append(idx)
    # Courses from before the student's current year (catch-up) fit anywhere.
    if not out and cyear < start_year:
        out = list(range(len(semesters)))
    return out  # empty => course is beyond the plan horizon, gets dropped


# ---------------------------------------------------------------------------
# Dream -> concepts

def expand_dream(dream):
    """Return (concepts, raw_tokens).

    concepts: list of (concept, source) where source is the phrase/word
    the student actually used.
    """
    lowered = " " + re.sub(r"[^a-zåäö0-9 ]+", " ", dream.lower()) + " "
    concepts = []
    seen = set()

    def add(concept, source):
        if concept and concept not in seen:
            seen.add(concept)
            concepts.append((concept, source))

    for phrase, tags in PHRASES.items():
        if f" {phrase} " in lowered:
            for tag in tags:
                add(tag, phrase)

    for token in TOKEN_RE.findall(lowered):
        if token in SYNONYMS:
            for tag in SYNONYMS[token]:
                add(tag, token)
        elif len(token) >= 4 and token not in STOPWORDS:
            add(token, token)

    raw_tokens = TOKEN_RE.findall(dream.lower())
    return concepts, raw_tokens


# ---------------------------------------------------------------------------
# Scoring

def language_ok(course, preference):
    """Can this student attend this course? (preference: any|en|fi)"""
    if preference == "any":
        return True
    return preference in course.get("language", "en")


def course_terms(course):
    """The searchable terms of a course: words + atomic tags + tag parts."""
    words = TOKEN_RE.findall(
        f"{course['name']} {course['outcome']} {course['program']}".lower()
    )
    tags = course.get("tags", [])
    tag_parts = [part for tag in tags for part in TOKEN_RE.findall(tag)]
    return words + tags + tag_parts


def build_idf(courses):
    n = len(courses)
    df = {}
    for c in courses:
        for term in set(course_terms(c)):
            df[term] = df.get(term, 0) + 1
    return {t: math.log(1 + n / (1 + d)) for t, d in df.items()}


def score_courses(dream, courses):
    """TF-IDF cosine score of the dream against every course.

    Returns {course_id: float}, plus concept hits per course are exposed via
    concept_hits().
    """
    concepts, raw_tokens = expand_dream(dream)
    idf = build_idf(courses)

    # Query vector: concepts weigh 1.0, raw words RAW_TOKEN_WEIGHT.
    query = {}
    for concept, _source in concepts:
        if concept in idf:
            query[concept] = query.get(concept, 0.0) + 1.0
    for token in raw_tokens:
        if token in idf and len(token) > 2:
            query[token] = query.get(token, 0.0) + RAW_TOKEN_WEIGHT

    query_norm = math.sqrt(sum(w * w * idf[t] ** 2 for t, w in query.items()))
    scores = {}
    for course in courses:
        terms = course_terms(course)
        tf = {}
        for t in terms:
            tf[t] = tf.get(t, 0) + 1
        doc_norm_sq = 0.0
        dot = 0.0
        tagset = set(course.get("tags", []))
        for t, count in tf.items():
            w = (1 + math.log(count)) * idf.get(t, 0.0)
            doc_norm_sq += w * w
            if t in query:
                dot += w * query[t] * idf[t]
                # bonus: concept matching a course tag verbatim
                if t in tagset:
                    dot += 0.35 * query[t] * idf[t]
        if query_norm > 0 and doc_norm_sq > 0:
            scores[course["id"]] = dot / (query_norm * math.sqrt(doc_norm_sq))
        else:
            scores[course["id"]] = 0.0
    return scores


def concept_hits(course, concepts, tags_only=False):
    """Which dream concepts hit this course.

    tags_only=True counts only verbatim tag matches - used for goal chips,
    so a goal is always something a chosen course actually teaches.
    """
    tagset = set(course.get("tags", []))
    terms = set(course_terms(course))
    hits = []
    for concept, source in concepts:
        if concept in tagset:
            hits.append((concept, source))
        elif not tags_only and concept in terms and concept not in hits:
            hits.append((concept, source))
    return hits


# ---------------------------------------------------------------------------
# Semester assignment

def assign_semesters(ranked_ids, start_year, catalog_by_id, max_courses=MAX_COURSES):
    """Place courses into semesters, respecting prerequisites and caps.

    ranked_ids is ordered best-first. Returns {course_id: semester_string}.
    Courses that do not fit the horizon are dropped.
    """
    semesters = semester_list(start_year)
    load = {i: 0 for i in range(len(semesters))}
    placement = {}

    selected = [cid for cid in ranked_ids if cid in catalog_by_id][:max_courses]
    selected_set = set(selected)

    def place(cid, forced_min=0):
        if cid in placement or cid not in catalog_by_id:
            return placement.get(cid)
        course = catalog_by_id[cid]
        min_idx = forced_min
        for pre in course.get("prereqs", []):
            if pre in selected_set and pre not in placement:
                place(pre, forced_min)
            if pre in placement:
                min_idx = max(min_idx, placement[pre] + 1)
        for idx in allowed_semester_indices(course, start_year, semesters):
            if idx >= min_idx and load[idx] < PERIOD_CAP:
                placement[cid] = idx
                load[idx] += 1
                return idx
        return None

    for cid in selected:
        place(cid)

    return {cid: semesters[idx] for cid, idx in placement.items()}


# ---------------------------------------------------------------------------
# The offline plan (same shape as llm.py output)

def offline_plan(dream, year, credits=None, language="any", catalog=None):
    catalog = catalog or load_catalog()
    courses = [c for c in catalog["courses"] if language_ok(c, language)]
    by_id = {c["id"]: c for c in courses}
    concepts, _raw = expand_dream(dream)
    scores = score_courses(dream, courses)

    ranked = [cid for cid, s in sorted(scores.items(), key=lambda kv: -kv[1])
              if s > 0.02]
    best = scores.get(ranked[0], 0.0) if ranked else 0.0
    if best < NO_MATCH_FLOOR:
        # Nothing matched convincingly: be honest, show the gaps,
        # refuse to build a junk plan.
        labeled = [(c, s) for c, s in concepts if c in CONCEPT_LABELS]
        if labeled:
            gap = (f"No course in this sample catalog clearly covers "
                   f"'{CONCEPT_LABELS[labeled[0][0]]}' (from "
                   f"\"{labeled[0][1]}\"). Ask your tutor about minors, "
                   f"exchange studies or a project course.")
        else:
            gap = ("No course in this sample catalog clearly matches this "
                   "dream. Golden Path refuses to guess - ask your tutor "
                   "about minors, exchange studies or project courses.")
        return {
            "dream_summary": "Your dream deserves a plan - this sample "
                             "catalog just could not map it convincingly.",
            "goals": [], "tracks": [], "courses": [], "semesters": [],
            "gaps": [gap],
            "careers": [],
        }

    placement = assign_semesters(ranked, year, by_id)
    chosen = [cid for cid in ranked if cid in placement]

    smin = min(scores[cid] for cid in chosen)
    smax = max(scores[cid] for cid in chosen)
    span = (smax - smin) or 1.0

    course_entries = []
    for rank, cid in enumerate(chosen):
        course = by_id[cid]
        hits = concept_hits(course, concepts)
        hit_tags = [h[0] for h in hits[:3]]
        sources = [h[1] for h in hits[:2]] or [dream.split()[0] if dream else "your dream"]
        quoted = " / ".join(dict.fromkeys(sources))
        reason = (f"Connects to '{quoted}' from your dream. "
                  f"{course['outcome']}")
        if hit_tags:
            reason = (f"Connects to '{quoted}': builds on "
                      f"{', '.join(hit_tags)}. {course['outcome']}")
        pre_names = [by_id[p]["name"] for p in course.get("prereqs", [])
                     if p in placement]
        why_now = f"Scheduled for {placement[cid]}"
        if pre_names:
            why_now += f", right after {', '.join(pre_names)}."
        else:
            why_now += "."
        course_entries.append({
            "id": cid,
            "priority": "core" if rank < 3 else
                        ("recommended" if rank < 6 else "stretch"),
            "reason": reason,
            "why_now": why_now,
        })

    # Goals: strongest concepts that a chosen course actually teaches
    # (tag matches only), shown with their human-readable labels.
    goal_sources = {}
    for cid in chosen:
        for concept, source in concept_hits(by_id[cid], concepts, tags_only=True):
            goal_sources.setdefault(concept, source)
    labeled = [(c, s) for c, s in goal_sources.items() if c in CONCEPT_LABELS]
    if not labeled:
        labeled = list(goal_sources.items())
    goals = [
        {
            "label": CONCEPT_LABELS.get(c, c.replace("-", " ")),
            "source": f'"{s}"',
        }
        for c, s in labeled[:5]
    ]

    # Tracks: share of matching score per program.
    program_scores = {}
    for cid in chosen:
        program = by_id[cid]["program"]
        program_scores[program] = program_scores.get(program, 0.0) + scores[cid]
    total = sum(program_scores.values()) or 1.0
    tracks = [
        {
            "name": name,
            "fit": int(round(100 * s / total)),
            "why": f"{int(round(100 * s / total))}% of your matched courses "
                   f"sit in {name}.",
        }
        for name, s in sorted(program_scores.items(),
                              key=lambda kv: -kv[1])[:3]
    ]

    # Semesters.
    semesters = semester_list(year)
    sem_groups = {sem: [] for sem in semesters}
    for cid in chosen:
        sem_groups[placement[cid]].append(cid)
    sem_list = [
        {
            "period": sem,
            "focus": by_id[sem_groups[sem][0]]["name"]
                     if sem_groups[sem] else "breathing room",
            "courses": sorted(sem_groups[sem], key=lambda c: -scores[c]),
        }
        for sem in semesters if sem_groups[sem]
    ]

    # Gaps: concepts the dream asked for that no chosen course covers.
    covered = set()
    for cid in chosen:
        covered.update(h[0] for h in concept_hits(by_id[cid], concepts))
    gaps = []
    for concept, source in concepts:
        if concept not in covered and concept in CONCEPT_LABELS and len(gaps) < 3:
            covered.add(concept)
            gaps.append(
                f"'{CONCEPT_LABELS[concept]}' from your dream is not covered "
                f"by this sample catalog - ask about minors, exchange "
                f"studies or project courses."
            )

    # Careers.
    careers = []
    for keys, career in CAREER_MAP:
        overlap = covered & keys
        if overlap:
            careers.append({**career, "_score": len(overlap)})
    careers = [
        {"title": c["title"], "path": c["path"]}
        for c in sorted(careers, key=lambda c: -c["_score"])[:3]
    ]

    top_goal = goals[0]["label"] if goals else "your dream"
    dream_summary = (f"You want a career built around {top_goal} - here is a "
                     f"concrete path from your year {year} to it.")

    return {
        "dream_summary": dream_summary,
        "goals": goals,
        "tracks": tracks,
        "courses": course_entries,
        "semesters": sem_list,
        "gaps": gaps,
        "careers": careers,
    }
