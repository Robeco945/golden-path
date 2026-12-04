# Golden Path

> **Turn your dreams into a concrete Metropolia study plan.**
> You describe the future you want — the job, the skills, the life. Golden
> Path translates it into actual courses, in the right order, ready to enroll in.

| Dream in | Plan out |
|---|---|
| *"I want to build my own AI startup that helps doctors monitor patients remotely."* | IT-2004 Machine Learning Foundations → IT-3002 Generative AI and LLM Applications → HT-3001 Health Data and Assistive Technology → IT-4002 Software Startup Project → … |

## The problem

Metropolia students can usually describe the future they want — *"I want to
build AI startups"*, *"I want to secure hospitals"*, *"I want to make games"*.
But the tools they are given show them **course catalogs, not paths**. Peppi
asks you to pick courses; it never asks what you are picking them *for*.
The result: arbitrary electives, missed prerequisites, and dreams postponed
to "after graduation". Tutor time is scarce and study plans (HOPS) are
bureaucratic documents, not conversations.

Golden Path makes the dream itself the input. The student writes one honest
paragraph in plain language — Finnish or English, the LLM engine handles both — and the app:

1. **Extracts goals** from the text — what this person actually wants to become.
2. **Maps them onto real courses** and shows which Metropolia programs fit best.
3. **Respects the language you can study in** — pick "English only" and the
   plan is built exclusively from English-taught courses. If a course that
   fits your dream is excluded because of its teaching language, Golden Path
   says so in the gaps instead of hiding it.
4. **Builds a chronological study plan** that respects prerequisites and
   semester caps, with a reason and a "why now" for every course.
5. **Names its blind spots** — skills the dream needs that the catalog lacks
   (honesty over flattery), plus realistic career paths.
6. **Hands over an enrollment kit** — the exact course codes to take to Peppi,
   an `.ics` calendar and the plan as JSON.

![Dream input](docs/screenshots/01-dream.png)

## How it works: two AI engines, cross-checking each other

```mermaid
flowchart TD
    A[Student's dream, plain text] --> B{LLM key configured?}
    B -- yes --> C[LLM engine\nllm.py - DeepSeek / any OpenAI-compatible API\ncatalog-grounded prompt, strict JSON]
    B -- no --> D
    C --> E[hallucination guard - app.py\nevery course id validated against the catalog,\nunknown ids dropped, facts re-attached from data]
    E --> F[TF-IDF matcher - matcher.py\nscores each pick - match % shown in the UI]
    F --> G[Study plan + enrollment kit]
    D[Offline engine - matcher.py\nphrase + synonym expansion,\nTF-IDF cosine, prereq-aware semesters] --> G
    C -. "slow / failed / sloppy output" .-> D
```

Four deliberate design decisions:

- **The LLM can recommend, but it cannot invent.** The prompt only offers
  course ids that exist in `data/courses.json`, and every model answer is
  validated: unknown ids are dropped, names/credits/periods are re-attached
  from the catalog, never trusted from the model.
- **Zero-setup demo.** No API key? The deterministic offline engine
  (TF-IDF over synonym- and phrase-expanded dream text, greedy
  prerequisite-aware semester assignment) produces the same result shape.
  Cloning reviewers get a working app in one command.
- **Two engines cross-check.** Even when the LLM picks the courses, the
  offline TF-IDF engine scores each pick — that is where the visible
  "match %" comes from.
- **Filters are upstream of the model.** The teaching-language preference
  removes ineligible courses *before* the LLM ever sees the catalog, so it
  cannot recommend a course the student cannot attend — and when a
  well-matching course was filtered out, the app names it in the gaps.

![Golden path results](docs/screenshots/02-golden-path.png)

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py        # → http://127.0.0.1:5000
```

Optional — unlock the LLM engine (DeepSeek or any OpenAI-compatible provider):

```bash
cp .env.example .env
# then set LLM_API_KEY=... in .env  (never commit .env)
```

A server-rendered example plan lives at [`/demo`](http://127.0.0.1:5000/demo) —
great for screenshots and sharing; the interactive version is the front page.

| Env var | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | *(empty)* | API key for the LLM engine (DeepSeek, OpenAI, Groq, OpenRouter, …) |
| `LLM_BASE_URL` | `https://api.deepseek.com` | OpenAI-compatible endpoint |
| `LLM_MODEL` | `deepseek-chat` | Model name at that endpoint |
| `PORT` | `5000` | Dev server port |

## The course catalog

`data/courses.json` is a **sample snapshot**: 35 courses across Information
Technology, Business Informatics, Health Technology and interdisciplinary
studies, modelled on Metropolia's public curricula — *not* an official Peppi
export. Each course carries a `language` field (`en`, `fi` or `fi+en`) for
the teaching-language filter. The catalog is data, not code: swap in a real
course feed and the app keeps working unchanged. The UI says so honestly on
every plan.

![Enrollment kit](docs/screenshots/03-enrollment-kit.png)

## Stack & decisions

- **Flask 2.3** (`app.py`, ~200 lines: routes, validation pipeline, `.env`
  loader) — no database on purpose: nothing about a student's dream is stored.
- **Python stdlib only** for both engines: `urllib` for the LLM call, `math`
  and `re` for TF-IDF. Dependencies: Flask, nothing else.
- **Vanilla JS + CSS** (`static/app.js`, `static/style.css`) — renders the
  plan, builds the enrollment kit (clipboard, `.ics`, JSON download).
- **Server-rendered `/demo`** shares one rendering pipeline with the API:
  Jinja mirrors what `app.js` builds, so plans are linkable and the demo
  works without JavaScript.

## Limitations & future work (honestly)

- The catalog is a sample; real Peppi data would make plans exact.
- No public Peppi enrollment API exists, so the "enrollment kit" bridges the
  last mile (codes + calendar) instead of automating it.
- Completed credits are not modeled yet — the plan starts from your current
  year, not from what you already passed.
- UI is English-only for now; Finnish is an obvious next step.
- Future: import your completed courses and re-plan around them, minors and
  exchange studies as plan options, saved shareable plans.

## Try these dreams

- *"I dream of founding an AI startup that helps doctors monitor patients remotely."*
- *"I want to become an ethical hacker protecting hospitals and banks."*
- *"Robots and smart homes fascinate me — I'd love to make everyday life easier with IoT."*

## License

MIT — see [LICENSE](LICENSE).
