/*
 * Golden Path — client side.
 *
 * Two modes, one file:
 *  1. Interactive (index.html): submit the dream form, render the plan JSON.
 *  2. Demo (demo.html): the plan is already server-rendered; we only wire the
 *     enrollment-kit buttons using the #plan-data JSON island.
 *
 * No frameworks: the rendering here mirrors templates/demo.html exactly.
 */

"use strict";

/* ---------------------------------------------------------------- helpers */

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function el(tag, className, html) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (html !== undefined) node.innerHTML = html;
  return node;
}

/* ------------------------------------------------------------- rendering */

function renderSummary(plan) {
  const section = el("section", "summary-card");
  section.appendChild(el("p", "summary", esc(plan.dream_summary)));
  const chips = el("div", "goal-chips");
  for (const goal of plan.goals || []) {
    const source = goal.source ? ` <em>· from ${esc(goal.source)}</em>` : "";
    chips.appendChild(el("span", "chip gold", `${esc(goal.label)}${source}`));
  }
  section.appendChild(chips);
  return section;
}

function renderTracks(plan) {
  const tracks = plan.tracks || [];
  if (!tracks.length) return null;
  const section = el("section", "tracks");
  section.appendChild(el("h2", null, "Best-fitting Metropolia programs"));
  for (const track of tracks) {
    const wrap = el("div", "track");
    wrap.appendChild(el("div", "track-head",
      `<span class="track-name">${esc(track.name)}</span>` +
      `<span class="track-fit">${Math.round(track.fit)}%</span>`));
    wrap.appendChild(el("div", "bar", `<span style="width:${Math.max(3, Math.min(100, track.fit))}%"></span>`));
    if (track.why) wrap.appendChild(el("p", "why", esc(track.why)));
    section.appendChild(wrap);
  }
  return section;
}

function courseCard(course) {
  const meta = el("div", "meta-row");
  meta.appendChild(el(
    "span",
    "badge prio" + (course.priority === "stretch" ? " outline" : ""),
    esc(course.priority)
  ));
  meta.appendChild(el("span", "badge", `${esc(course.ects)} ECTS`));
  meta.appendChild(el("span", "badge", `catalog: ${esc(course.period)}`));
  const article = el("article", `course prio-${esc(course.priority)}`);
  article.appendChild(el("div", "course-head",
    `<div class="course-title"><span class="code">${esc(course.id)}</span>${esc(course.name)}</div>` +
    `<span class="match-pill">${Math.round(course.match)}% match</span>`));
  article.appendChild(meta);
  article.appendChild(el("p", "reason", esc(course.reason)));
  if (course.why_now) article.appendChild(el("p", "why-now", esc(course.why_now)));
  return article;
}

function renderPath(plan) {
  const section = el("section", "path-section");
  section.appendChild(el("h2", null, "Your golden path"));
  const path = el("div", "path");
  for (const semester of plan.semesters || []) {
    const segment = el("div", "segment");
    segment.appendChild(el("span", "dot"));

    const info = el("div", "node-info");
    info.appendChild(el("h3", null, esc(semester.period)));
    if (semester.focus) info.appendChild(el("p", "focus", esc(semester.focus)));
    segment.appendChild(info);

    const cards = el("div", "cards");
    const byId = {};
    for (const course of plan.courses || []) byId[course.id] = course;
    for (const cid of semester.courses || []) {
      if (byId[cid]) cards.appendChild(courseCard(byId[cid]));
    }
    if (cards.childElementCount) {
      segment.appendChild(cards);
      path.appendChild(segment);
    }
  }
  section.appendChild(path);
  return section;
}

function renderGaps(plan) {
  const gaps = plan.gaps || [];
  if (!gaps.length) return null;
  const section = el("section", "gaps");
  section.appendChild(el("h2", null, "What this catalog cannot give you (yet)"));
  const list = el("ul");
  for (const gap of gaps) list.appendChild(el("li", null, esc(gap)));
  section.appendChild(list);
  section.appendChild(el("p", "fineprint",
    "Honesty over flattery: a good plan names its blind spots. " +
    "Ask your tutor about minors, exchange studies and project courses."));
  return section;
}

function renderCareers(plan) {
  const careers = plan.careers || [];
  if (!careers.length) return null;
  const section = el("section", "careers");
  section.appendChild(el("h2", null, "Where this path can lead"));
  const grid = el("div", "career-grid");
  for (const career of careers) {
    grid.appendChild(el("div", "career",
      `<h3>${esc(career.title)}</h3><p>${esc(career.path)}</p>`));
  }
  section.appendChild(grid);
  return section;
}

function renderKit(plan) {
  const section = el("section", "kit");
  section.appendChild(el("h2", null, "Enrollment kit"));
  section.appendChild(el("p", "kit-lede", "Take these to Peppi. Check them off as you enroll:"));
  const list = el("ul", "kit-list");
  for (const course of plan.courses || []) {
    list.appendChild(el("li", null,
      `<label><input type="checkbox" class="kit-check">` +
      `<span class="code">${esc(course.id)}</span>` +
      `<span class="kit-name">${esc(course.name)}</span>` +
      `<span class="kit-when">${esc(course.period)}</span></label>`));
  }
  section.appendChild(list);

  const actions = el("div", "kit-actions");
  actions.appendChild(el("button", "btn", "Copy course codes"));
  actions.appendChild(el("button", "btn", "Download .ics calendar"));
  actions.appendChild(el("button", "btn", "Download plan.json"));
  section.appendChild(actions);
  section.appendChild(el("p", "fineprint",
    "Always confirm your plan with your tutor before enrolling."));
  return section;
}

function renderEngineNote(plan) {
  const engineName = plan.engine === "llm" && plan.model
    ? plan.model
    : "the offline matching engine";
  const seconds = ((plan.elapsed_ms || 0) / 1000).toFixed(1);
  const label = (plan.input && plan.input.language_label)
    || "courses in any language";
  const eligible = plan.eligible_size || plan.catalog_size;
  return el("p", "engine-note",
    `Planned with <strong>${esc(engineName)}</strong> in ${esc(seconds)} s` +
    ` · ${esc(label)}` +
    ` · catalog: ${esc(eligible)}/${esc(plan.catalog_size)} courses (sample snapshot)`);
}

function renderPlan(plan) {
  const results = document.getElementById("results");
  results.innerHTML = "";
  results.hidden = false;
  results.appendChild(renderSummary(plan));
  for (const part of [renderTracks(plan), renderPath(plan), renderGaps(plan),
                      renderCareers(plan)]) {
    if (part) results.appendChild(part);
  }
  results.appendChild(renderKit(plan));
  results.appendChild(renderEngineNote(plan));
  wireKitButtons(results, plan);
}

/* --------------------------------------------------------- enrollment kit */

function download(filename, content, type) {
  const blob = new Blob([content], { type: type || "application/octet-stream" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function icsDate(semester) {
  // Academic year starts in August of the current calendar year.
  const now = new Date();
  const academicStart = (now.getMonth() >= 7) ? now.getFullYear() : now.getFullYear() - 1;
  const match = /^Y(\d+)\s+(Autumn|Spring)$/.exec(semester.period || "");
  if (!match) return null;
  const year = +match[1];
  const term = match[2];
  return term === "Autumn"
    ? { stamp: `${academicStart + year - 1}0901`, date: new Date(academicStart + year - 1, 8, 1) }
    : { stamp: `${academicStart + year}0112`, date: new Date(academicStart + year, 0, 12) };
}

function buildIcs(plan) {
  const lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Golden Path//EN", "CALSCALE:GREGORIAN"];
  const byId = {};
  for (const course of plan.courses || []) byId[course.id] = course;
  let counter = 0;
  for (const semester of plan.semesters || []) {
    const slot = icsDate(semester);
    if (!slot) continue;
    for (const cid of semester.courses || []) {
      const course = byId[cid];
      if (!course) continue;
      counter += 1;
      const description = (course.reason || "")
        .replace(/([,;])/g, "\\$1").replace(/\n/g, "\\n");
      lines.push(
        "BEGIN:VEVENT",
        `UID:goldenpath-${counter}@demo`,
        `DTSTAMP:${slot.stamp}T090000Z`,
        `DTSTART;VALUE=DATE:${slot.stamp}`,
        `SUMMARY:${course.id} ${course.name} (${semester.period})`,
        `DESCRIPTION:${description}`,
        "END:VEVENT"
      );
    }
  }
  lines.push("END:VCALENDAR");
  return lines.join("\r\n");
}

function wireKitButtons(scope, plan) {
  const buttons = scope.querySelectorAll(".kit-actions .btn");
  if (buttons.length < 3) return;
  const [copyBtn, icsBtn, jsonBtn] = buttons;

  copyBtn.addEventListener("click", async () => {
    const codes = (plan.courses || []).map((course) => course.id).join(", ");
    try {
      await navigator.clipboard.writeText(codes);
      copyBtn.textContent = "Copied!";
    } catch {
      copyBtn.textContent = codes; // clipboard blocked: show codes instead
    }
    setTimeout(() => { copyBtn.textContent = "Copy course codes"; }, 2000);
  });

  icsBtn.addEventListener("click", () => {
    download("golden-path.ics", buildIcs(plan), "text/calendar");
  });

  jsonBtn.addEventListener("click", () => {
    download("golden-path.json", JSON.stringify(plan, null, 2), "application/json");
  });
}

/* ------------------------------------------------------------- page modes */

function initInteractive() {
  const form = document.getElementById("find-path");
  const results = document.getElementById("results");
  if (!form || !results) return;

  const dreamInput = document.getElementById("dream");
  const yearInput = document.getElementById("year");
  const creditsInput = document.getElementById("credits");
  const languageInput = document.getElementById("language");

  for (const chip of document.querySelectorAll(".chip[data-dream]")) {
    chip.addEventListener("click", () => {
      dreamInput.value = chip.dataset.dream;
      dreamInput.focus();
    });
  }

  form.addEventListener("click", async () => {
    const dream = dreamInput.value.trim();
    if (!dream) {
      results.hidden = false;
      results.innerHTML = "";
      results.appendChild(el("div", "error-card",
        "Tell us your dream first — even one sentence works."));
      return;
    }
    form.disabled = true;
    form.textContent = "Mapping your golden path…";
    results.hidden = false;
    results.innerHTML =
      '<div class="loader"><span class="spinner"></span>' +
      "Reading your dream, matching it against the catalog…</div>";

    try {
      const response = await fetch("/api/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dream,
          year: yearInput.value,
          credits: creditsInput.value || null,
          language: languageInput ? languageInput.value : "any",
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "planning failed");
      renderPlan(data);
      results.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      results.innerHTML = "";
      results.appendChild(el("div", "error-card",
        `Something went wrong: ${esc(err.message)} — try again in a moment.`));
    } finally {
      form.disabled = false;
      form.textContent = "Find my golden path";
    }
  });
}

function initDemo() {
  const island = document.getElementById("plan-data");
  if (!island) return;
  try {
    const plan = JSON.parse(island.textContent);
    wireKitButtons(document, plan);
  } catch (err) {
    console.error("could not parse plan data", err);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initDemo();
  initInteractive();
});
