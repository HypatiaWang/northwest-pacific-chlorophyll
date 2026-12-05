const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require(process.env.NEMURO_PLAYWRIGHT);

async function check() {
  const base = process.argv[2] || "http://127.0.0.1:8769";
  const output = path.join(__dirname, "results", "nemuro");
  const browser = await chromium.launch({
    executablePath: process.env.NEMURO_BROWSER,
    headless: true,
    args: ["--disable-background-networking", "--no-first-run"],
  });
  const errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 960 }, acceptDownloads: true });
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(base, { waitUntil: "networkidle", timeout: 40000 });
    await page.waitForFunction(() => {
      const canvas = document.querySelector(".chart-map");
      return document.querySelector("#comparison-date").textContent.includes("真实驱动条件回报")
        && canvas.mapBox?.w > 0;
    });
    assert.equal(await page.locator("#comparison-title + p").textContent().then(t => t.includes("真实驱动")), true);
    assert.equal(await page.locator(".chart-map").count(), 3);
    await page.screenshot({ path: path.join(output, "地图浏览器验收.png"), fullPage: true });

    await Promise.all([
      page.waitForResponse(response => response.url().includes("/api/map?month=2026-04") && response.ok()),
      page.locator("#month").evaluate(el => {
        el.value = "2026-04";
        el.dispatchEvent(new Event("change", { bubbles: true }));
      }),
    ]);
    await page.locator("#unavailable").waitFor({ state: "visible" });
    assert.match(await page.locator("#unavailable").textContent(), /无卫星实测/);

    await page.locator('button[data-view="forecast"]').click();
    assert.equal(await page.locator("#forecast-mode").inputValue(), "LLM-R2");
    await page.locator("#forecast-lon").fill("167.5");
    await page.locator("#forecast-lat").fill("49.5");
    await page.locator("#forecast-year").selectOption("2026");
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url().includes("/api/forecast?") && r.ok()),
      page.locator("#forecast-run").click(),
    ]);
    const result = await response.json();
    assert.equal(result.model_mode, "LLM-R2");
    assert.equal(result.model_available, true);
    assert.equal(result.months.length, 12);
    await page.locator("#forecast-results").waitFor({ state: "visible" });
    assert.match(await page.locator("#forecast-warning").textContent(), /无卫星实测/);
    assert.ok((await page.locator("#forecast-months tr").count()) >= 12);
    await page.screenshot({ path: path.join(output, "站点浏览器验收.png"), fullPage: true });

    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.locator("#forecast-export").click(),
    ]);
    const filename = download.suggestedFilename();
    const chunks = [];
    for await (const part of await download.createReadStream()) chunks.push(part);
    const csv = Buffer.concat(chunks).toString("utf8").trim().split(/\r?\n/);
    const header = csv[0].replace(/^\uFEFF/, "").split(",");
    const columns = Object.fromEntries(header.map((key, index) => [key, index]));
    assert.match(filename, /LLM-R2/);
    assert.equal(csv.length, 13);
    for (const [index, line] of csv.slice(1).entries()) {
      const row = line.split(",");
      assert.equal(row[columns.model_mode], "LLM-R2");
      assert.equal(row[columns.parameter_lock_sha256], result.parameter_lock_sha256);
      assert.equal(Number(row[columns.nemuro_mg_m3]), result.months[index].model);
      assert.equal(row[columns.satellite_mg_m3], "");
    }
    assert.deepEqual(errors, []);
    const status = { historicalMap: true, futureMissingShown: true, stationCurve: true,
                     exportMatchesApi: true, pageErrors: errors };
    await fs.writeFile(path.join(output, "浏览器验收.json"), JSON.stringify(status, null, 2), "utf8");
    console.log(status);
  } finally {
    await browser.close();
  }
}

check().catch(error => { console.error(error); process.exitCode = 1; });
