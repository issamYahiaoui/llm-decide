// Drive the playground in Chromium: the default example, edited inputs, a preset by keyboard,
// a readable input error, the theme switch, phone width, and no request leaving the site.
//   node site/e2e/playground.cjs [base URL]   (default: serves site/dist on a free port)
const assert = require("node:assert/strict");
const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const DIST = path.join(__dirname, "..", "dist");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".zip": "application/zip", ".whl": "application/zip", ".py": "text/plain", ".woff2": "font/woff2", ".svg": "image/svg+xml" };

function serve() {
  const server = http.createServer((req, res) => {
    let file = path.join(DIST, decodeURIComponent(new URL(req.url, "http://x").pathname));
    if (!file.startsWith(DIST)) return res.writeHead(403).end();
    if (fs.existsSync(file) && fs.statSync(file).isDirectory()) file = path.join(file, "index.html");
    if (!fs.existsSync(file)) return res.writeHead(404).end();
    res.writeHead(200, { "content-type": TYPES[path.extname(file)] ?? "application/octet-stream" });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
}

async function main() {
  const server = process.argv[2] ? null : await serve();
  const base = process.argv[2]?.replace(/\/$/, "") ?? `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const origin = new URL(base).origin;
  const foreign = [];
  page.on("request", (r) => { if (new URL(r.url()).origin !== origin && !r.url().startsWith("data:")) foreign.push(r.url()); });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));

  const started = Date.now();
  await page.goto(`${base}/playground/`);
  await page.waitForSelector("html[data-ready=true]", { timeout: 90_000 });
  const state = () => page.textContent("#state");
  const answer = () => page.textContent("#answer");
  const settle = () => page.waitForTimeout(400);
  await settle();
  console.log(`ready in ${Date.now() - started} ms`);

  // Default example: the first preset, decided from log-probabilities.
  assert.equal(await state(), "Decided");
  assert.equal(await answer(), "no");
  assert.match(await page.textContent("#detail"), /P = 0\.980 ≥ threshold 0\.70 · via log-probabilities/);
  assert.equal(await page.locator("#dist table.data tbody tr").count(), 2);

  // Edited input: new log-probabilities flip the answer.
  await page.fill("#logprobs", '{"Yes": -0.1, " yes": -3, "No": -2.5}');
  await settle();
  assert.equal(await answer(), "yes");

  // Raising the threshold makes it abstain.
  await page.fill("#threshold", "0.99");
  await settle();
  assert.equal(await state(), "Abstains");

  // Broken JSON is a readable error, not a crash.
  await page.fill("#logprobs", "{ nope");
  await settle();
  assert.equal(await state(), "Input error");
  assert.match(await answer(), /Log-probabilities: not valid JSON/);

  // A preset by keyboard: sampled one-of question abstains at 0.70.
  await page.focus("#presets .chip:nth-child(2)");
  await page.keyboard.press("Enter");
  await settle();
  assert.equal(await state(), "Abstains");
  assert.match(await answer(), /B: neutral/);
  assert.equal(await page.locator("#dist th", { hasText: "95% interval" }).count(), 1);

  // Forcing log-probabilities on the fallback preset gives a typed failure.
  await page.click("#presets .chip:nth-child(4)");
  await page.selectOption("#method", "logprobs");
  await settle();
  assert.equal(await state(), "Failure");
  assert.equal(await answer(), "no_valid_answer");

  // Dark by default; the icon switch turns light and is remembered.
  assert.equal(await page.getAttribute("html", "data-theme"), null);
  await page.click("button.theme");
  assert.equal(await page.getAttribute("html", "data-theme"), "light");
  await page.reload();
  assert.equal(await page.getAttribute("html", "data-theme"), "light");

  // Phone width: no sideways scroll.
  await page.setViewportSize({ width: 375, height: 800 });
  await page.waitForSelector("html[data-ready=true]", { timeout: 90_000 });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  assert.ok(overflow <= 0, `page scrolls sideways by ${overflow}px at 375px`);

  assert.deepEqual(foreign, [], "requests left the site");
  assert.deepEqual(errors, [], "page errors");
  await browser.close();
  server?.close();
  console.log("playground e2e passed");
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
