// Playground: fills the form from a preset, runs llm-decide under Pyodide on every edit, and
// renders the result with the shared blocks from ink.js. Nothing is sent anywhere.
const BASE = "/playground/";
const $ = (id) => document.getElementById(id);
const form = $("input");
const fields = ["kind", "method", "text", "options", "low", "high", "subject", "logprobs", "samples", "threshold"];

let presets = [];
let bridge = null;
let latest = 0;
let timer = 0;

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function fill(preset) {
  const { question, ...rest } = preset.input;
  const values = { ...rest, kind: question.kind, text: question.text, options: (question.options ?? []).join("\n"), low: question.low ?? 1, high: question.high ?? 5 };
  for (const name of fields) $(name).value = values[name];
  for (const chip of $("presets").children) chip.setAttribute("aria-pressed", String(chip.dataset.id === preset.id));
  sync();
}

function sync() {
  const kind = $("kind").value;
  for (const node of form.querySelectorAll("[data-for]")) node.hidden = node.dataset.for !== kind;
  $("threshold-value").textContent = Number($("threshold").value).toFixed(2);
}

function payload() {
  const kind = $("kind").value;
  const question = { kind, text: $("text").value };
  if (kind === "one_of") question.options = $("options").value.split("\n");
  if (kind === "scale") Object.assign(question, { low: Number($("low").value), high: Number($("high").value) });
  return {
    question,
    subject: $("subject").value,
    logprobs: $("logprobs").value,
    samples: $("samples").value,
    method: $("method").value,
    threshold: Number($("threshold").value),
  };
}

function setState(kind, word, answer, detail) {
  const state = $("state");
  state.className = `state ${kind}`;
  state.textContent = word;
  $("answer").textContent = answer;
  $("detail").textContent = detail;
}

const pct = (p) => `${(p * 100).toFixed(1)}%`;
const METHOD = { logprobs: "log-probabilities", sampling: "sampling" };

function describe(outcome) {
  const d = outcome.distribution;
  const parts = [`via ${METHOD[d.method]}`, `coverage ${pct(d.coverage)}`];
  if (d.samples) parts.push(`${d.samples} valid samples`);
  parts.push(`${outcome.usage.requests} provider ${outcome.usage.requests === 1 ? "request" : "requests"}`);
  return parts.join(" · ");
}

function distTable(result) {
  const d = result.outcome.distribution;
  const table = make("table", "data");
  const head = table.createTHead().insertRow();
  const columns = [["Key", ""], ["Answer", ""], ["Probability", "num"]];
  if (d.intervals) columns.push(["95% interval", "num"]);
  for (const [name, cls] of columns) head.append(make("th", cls, name));
  const body = table.createTBody();
  for (const [key, label] of Object.entries(result.keys)) {
    const p = d.probabilities[key];
    const row = body.insertRow();
    row.append(make("td", "", key));
    const answer = make("td", "", label);
    const bar = make("span", "bar");
    const fillBar = make("i");
    fillBar.style.width = pct(p);
    bar.append(fillBar);
    bar.setAttribute("aria-hidden", "true");
    answer.append(bar);
    row.append(answer);
    const prob = make("td", "num", p.toFixed(3));
    prob.dataset.value = String(p);
    row.append(prob);
    if (d.intervals) {
      const i = d.intervals[key];
      row.append(make("td", "num", `${i.low.toFixed(2)} to ${i.high.toFixed(2)}`));
    }
  }
  $("dist").replaceChildren(table);
  window.ink?.table(table);
}

function showBlocks(result) {
  const prompt = $("prompt");
  prompt.textContent = result.prompt.map((m) => `${m.role}:\n${m.content}`).join("\n\n");
  window.ink?.code(prompt);
  const pre = make("pre");
  $("outcome-block").replaceChildren($("outcome-block").querySelector("figcaption"), pre);
  if (window.ink) window.ink.json(pre, result.outcome);
  else pre.textContent = JSON.stringify(result.outcome, null, 2);
  $("prompt-block").hidden = false;
  $("outcome-block").hidden = false;
}

function render(result) {
  if (result.error) {
    setState("fail", "Input error", result.error, "Fix the field above; the last result is cleared.");
    $("dist-block").hidden = $("prompt-block").hidden = $("outcome-block").hidden = true;
    return;
  }
  const v = result.verdict;
  if (v.state === "failure") {
    setState("fail", "Failure", v.kind, `${v.message}. A DecisionFailure is returned, never raised.`);
    $("dist-block").hidden = true;
  } else {
    const label = v.label === v.answer ? v.answer : `${v.answer}: ${v.label}`;
    const sign = v.state === "answer" ? "≥" : "<";
    const lead = `P = ${v.confidence.toFixed(3)} ${sign} threshold ${v.threshold.toFixed(2)}`;
    if (v.state === "answer") setState("ok", "Decided", label, `${lead} · ${describe(result.outcome)}`);
    else setState("warn", "Abstains", `Not sure enough (best guess ${label})`, `${lead} · ${describe(result.outcome)}`);
    distTable(result);
    $("dist-block").hidden = false;
  }
  showBlocks(result);
}

async function run() {
  if (!bridge) return;
  const ticket = ++latest;
  let result;
  try {
    result = JSON.parse(await bridge.run(JSON.stringify(payload())));
  } catch (error) {
    result = { error: `The playground hit an unexpected error: ${error.message ?? error}` };
  }
  if (ticket === latest) render(result);
}

function schedule() {
  sync();
  clearTimeout(timer);
  timer = setTimeout(run, 120);
}

async function start() {
  const [presetList, manifest] = await Promise.all(
    ["presets.json", "manifest.json"].map((name) => fetch(BASE + name).then((r) => r.json())),
  );
  presets = presetList;
  for (const preset of presets) {
    const chip = make("button", "chip", preset.name);
    chip.type = "button";
    chip.dataset.id = preset.id;
    chip.addEventListener("click", () => {
      fill(preset);
      run();
    });
    $("presets").append(chip);
  }
  fill(presets[0]);
  form.addEventListener("input", schedule);
  form.addEventListener("submit", (event) => event.preventDefault());

  const { loadPyodide } = await import(`${BASE}pyodide/pyodide.mjs`);
  const pyodide = await loadPyodide({ indexURL: `${BASE}pyodide/` });
  await pyodide.loadPackage(manifest.wheels.map((wheel) => new URL(`${BASE}wheels/${wheel}`, location.href).href));
  const source = await fetch(`${BASE}verdict_playground.py`).then((r) => r.text());
  pyodide.FS.writeFile("/home/pyodide/verdict_playground.py", source);
  bridge = pyodide.pyimport("verdict_playground");
  document.documentElement.dataset.ready = "true";
  await run();
}

start().catch((error) => {
  setState("fail", "Could not start", "Python did not load in this browser.", String(error.message ?? error));
});
