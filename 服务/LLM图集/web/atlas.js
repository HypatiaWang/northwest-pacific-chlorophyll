"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));
const state = { view: "comparison", region: "all", month: "2022-04", which: "high", driver: "mld" };
const CHL = ["#e7f6d5", "#b7dfa4", "#72b89c", "#2e8f85", "#1a597b", "#14355d"];
const SIGNED = ["#205483", "#70a7cc", "#f4f4e7", "#df9a73", "#983d2c"];
const ERROR = ["#eef7f4", "#add5ce", "#5d9b9c", "#396d84", "#354965"];
const MODEL = "#28536f";
const OBS = "#08796c";
const cachedMaps = new Map();
let atlas, meta, land, currentMap, currentCase, errorMap, pointSeries, row, col;
let monthRequest = 0, pointRequest = 0, caseRequest = 0, monthTimer;

function rgb(hex) {
  return [1, 3, 5].map((index) => parseInt(hex.slice(index, index + 2), 16));
}

function palette(stops) {
  const colors = stops.map(rgb);
  return Array.from({ length: 256 }, (_, i) => {
    const x = i * (colors.length - 1) / 255;
    const j = Math.min(Math.floor(x), colors.length - 2);
    return colors[j].map((value, k) => Math.round(value + (colors[j + 1][k] - value) * (x - j)));
  });
}
const colors = { chl: palette(CHL), signed: palette(SIGNED), error: palette(ERROR) };

function number(value, digits = 3, sign = false) {
  if (!Number.isFinite(value)) return "—";
  return (sign && value > 0 ? "+" : "") + value.toFixed(digits);
}
function percent(value) {
  return Number.isFinite(value) ? (100 * value).toFixed(1) + "%" : "—";
}
const dateText = (date) => date.slice(0, 4) + " 年 " + Number(date.slice(5, 7)) + " 月";
const status = (message = "") => { $("#status").textContent = message; };
async function fetchData(url, as = "json") {
  const response = await fetch(url);
  if (!response.ok) throw new Error("数据服务返回 " + response.status);
  return response[as]();
}

function setup(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  if (width < 12 || height < 12) return null;
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  return { ctx, width, height };
}

function raster(field, kind, limit) {
  const cols = meta.longitude.length;
  const rows = meta.latitude.length;
  const fd = document.createElement("canvas");
  fd.width = cols;
  fd.height = rows;
  const ctx = fd.getContext("2d");
  const pixels = ctx.createImageData(cols, rows);
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < cols; i++) {
      const value = field[j * cols + i];
      if (!Number.isFinite(value)) continue;
      let fraction;
      if (kind === "chl") {
        if (value < 0) continue;
        fraction = (Math.log(Math.max(value, 1e-12)) - Math.log(.05)) / Math.log(80);
      } else if (kind === "error") {
        fraction = value / limit;
      } else {
        fraction = (value + limit) / (2 * limit);
      }
      const [r, g, b] = colors[kind][Math.max(0, Math.min(255, Math.round(fraction * 255)))];
      const a = ((rows - j - 1) * cols + i) * 4;
      pixels.data[a] = r;
      pixels.data[a + 1] = g;
      pixels.data[a + 2] = b;
      pixels.data[a + 3] = 255;
    }
  }
  ctx.putImageData(pixels, 0, 0);
  return fd;
}

function map(canvas, field, { kind = "chl", limit = 2, region = state.region, marker = false, small = false } = {}) {
  const drawing = setup(canvas);
  if (!drawing) return;
  const { ctx, width, height } = drawing;
  const margin = small ? { l: 3, r: 4, t: 3, b: 4 } : { l: 31, r: 17, t: 5, b: 22 };
  const w = width - margin.l - margin.r;
  const h = height - margin.t - margin.b;
  const x = (v) => margin.l + (v - 120) / 60 * w;
  const y = (v) => margin.t + (55 - v) / 35 * h;
  canvas.mapBox = { w, h, x: margin.l, y: margin.t };
  ctx.fillStyle = field || !small ? "#ecf1f2" : "#cbdfe3";
  ctx.fillRect(margin.l, margin.t, w, h);
  ctx.save();
  ctx.beginPath();
  ctx.rect(margin.l, margin.t, w, h);
  ctx.clip();
  if (field) {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(raster(field, kind, limit), x(119.875), y(55.125), w * 60.25 / 60, h * 35.25 / 35);
  }
  ctx.lineWidth = .7;
  ctx.strokeStyle = "rgba(38, 76, 85, .29)";
  ctx.setLineDash([2, 3]);
  for (const lon of [130, 140, 150, 160, 170]) {
    ctx.beginPath(); ctx.moveTo(x(lon), y(55)); ctx.lineTo(x(lon), y(20)); ctx.stroke();
  }
  for (const lat of [25, 30, 35, 40, 45, 50]) {
    ctx.beginPath(); ctx.moveTo(x(120), y(lat)); ctx.lineTo(x(180), y(lat)); ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.fillStyle = "#d8ded9";
  ctx.strokeStyle = "#61777a";
  ctx.lineWidth = small ? .46 : .68;
  for (const polygon of land) {
    ctx.beginPath();
    for (const ring of polygon) {
      ctx.moveTo(x(ring[0][0]), y(ring[0][1]));
      for (let i = 1; i < ring.length; i++) ctx.lineTo(x(ring[i][0]), y(ring[i][1]));
      ctx.closePath();
    }
    ctx.fill("evenodd");
    ctx.stroke();
  }
  const [left, right, bottom, top] = atlas.regions[region].bounds;
  if (region !== "all" || small) {
    if (small) {
      ctx.fillStyle = "rgba(17, 106, 109, .17)";
      ctx.fillRect(x(left), y(top), x(right) - x(left), y(bottom) - y(top));
    }
    const bounds = [x(left) + .5, y(top) + .5, x(right) - x(left) - 1, y(bottom) - y(top) - 1];
    ctx.setLineDash(small ? [] : [5, 3]);
    if (field) {
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(249, 248, 234, .79)";
      ctx.strokeRect(...bounds);
    }
    ctx.lineWidth = 1.1;
    ctx.strokeStyle = "#264850";
    ctx.strokeRect(...bounds);
    ctx.setLineDash([]);
  }
  if (marker && Number.isInteger(row)) {
    const px = x(meta.longitude[col]);
    const py = y(meta.latitude[row]);
    ctx.beginPath(); ctx.moveTo(px - 6, py); ctx.lineTo(px + 6, py);
    ctx.moveTo(px, py - 6); ctx.lineTo(px, py + 6);
    ctx.lineWidth = 3; ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.lineWidth = 1.4; ctx.strokeStyle = "#16313b"; ctx.stroke();
  }
  if (!small && width >= 200) {
    ctx.font = '10px "Microsoft YaHei UI", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 2.8;
    ctx.strokeStyle = "rgba(246, 249, 246, .78)";
    ctx.fillStyle = "#244750";
    const names = [["日本海", 135, 43.8], ["鄂霍次克海", 151, 52.6], ["西北太平洋", 163.8, 25]];
    for (const [label, lon, lat] of names) {
      ctx.strokeText(label, x(lon), y(lat));
      ctx.fillText(label, x(lon), y(lat));
    }
  }
  ctx.restore();
  ctx.lineWidth = .8;
  ctx.strokeStyle = "#71878a";
  ctx.strokeRect(margin.l, margin.t, w, h);
  if (small) return;
  ctx.fillStyle = "#4a626b";
  ctx.font = '10px "Microsoft YaHei UI", sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const lon of [120, 140, 160, 180]) ctx.fillText(lon + "°E", x(lon), margin.t + h + 6);
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const lat of [20, 30, 40, 50]) ctx.fillText(lat + "°N", margin.l - 5, y(lat));
}

function plot(canvas, tracks, labels, { zero = false, active = -1, unit = "", band = null } = {}) {
  const drawing = setup(canvas);
  if (!drawing) return;
  const { ctx, width, height } = drawing;
  const margin = { l: 49, r: 16, t: 23, b: 24 };
  const w = width - margin.l - margin.r;
  const h = height - margin.t - margin.b;
  const values = tracks.flatMap((track) => track.data.filter(Number.isFinite));
  if (band) values.push(...band.low.filter(Number.isFinite), ...band.high.filter(Number.isFinite));
  if (!values.length) {
    ctx.fillStyle = "#5d7178";
    ctx.font = '13px "Microsoft YaHei UI", sans-serif';
    ctx.fillText("该格点无有效数据", 16, 28);
    return;
  }
  let min = Math.min(...values);
  let max = Math.max(...values);
  if (zero) {
    const extent = Math.max(Math.abs(min), Math.abs(max), .001);
    min = -extent * 1.06;
    max = extent * 1.06;
  } else {
    min = Math.min(0, min);
    max = Math.max(min + .001, max * 1.07);
  }
  const xp = (i) => margin.l + i * w / Math.max(1, labels.length - 1);
  const yp = (value) => margin.t + (max - value) / (max - min) * h;
  ctx.font = '10px "Microsoft YaHei UI", sans-serif';
  ctx.fillStyle = "#506973";
  ctx.fillText(unit, 7, 13);
  for (let i = 0; i <= 4; i++) {
    const value = min + i * (max - min) / 4;
    const marker = yp(value);
    ctx.strokeStyle = Math.abs(value) < 1e-9 ? "#a4b9bd" : "#dae4e6";
    ctx.lineWidth = Math.abs(value) < 1e-9 ? 1.1 : .7;
    ctx.beginPath(); ctx.moveTo(margin.l, marker); ctx.lineTo(width - margin.r, marker); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(value.toFixed(max - min < .2 ? 3 : max - min < 3 ? 2 : 1), margin.l - 5, marker);
  }
  if (active >= 0) {
    ctx.strokeStyle = "#ad875f"; ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(xp(active), margin.t); ctx.lineTo(xp(active), height - margin.b); ctx.stroke();
    ctx.setLineDash([]);
  }
  if (band) {
    ctx.fillStyle = "rgba(40, 83, 111, .12)";
    for (let i = 1; i < labels.length; i++) {
      if (![band.low[i - 1], band.low[i], band.high[i - 1], band.high[i]].every(Number.isFinite)) continue;
      ctx.beginPath();
      ctx.moveTo(xp(i - 1), yp(band.low[i - 1]));
      ctx.lineTo(xp(i), yp(band.low[i]));
      ctx.lineTo(xp(i), yp(band.high[i]));
      ctx.lineTo(xp(i - 1), yp(band.high[i - 1]));
      ctx.closePath(); ctx.fill();
    }
  }
  for (const track of tracks) {
    ctx.strokeStyle = track.color;
    ctx.lineWidth = 2;
    ctx.setLineDash(track.dash || []);
    ctx.beginPath();
    let joined = false;
    track.data.forEach((value, i) => {
      if (!Number.isFinite(value)) { joined = false; return; }
      if (joined) ctx.lineTo(xp(i), yp(value));
      else ctx.moveTo(xp(i), yp(value));
      joined = true;
    });
    ctx.stroke();
    ctx.setLineDash([]);
    if (labels.length <= 33) {
      ctx.fillStyle = track.color;
      track.data.forEach((value, i) => {
        if (!Number.isFinite(value)) return;
        ctx.beginPath(); ctx.arc(xp(i), yp(value), i === active ? 3.5 : 2.1, 0, Math.PI * 2); ctx.fill();
      });
    }
  }
  const ticks = Math.min(labels.length, width <= 420 ? 6 : 10);
  ctx.fillStyle = "#506973"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let j = 0; j < ticks; j++) {
    const i = Math.round(j * (labels.length - 1) / (ticks - 1));
    ctx.fillText(labels[i], xp(i), height - margin.b + 6);
  }
}

function dl(el, fields) {
  el.replaceChildren(...fields.map(([label, value, suffix]) => {
    const block = document.createElement("div");
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = label;
    dd.textContent = value;
    if (suffix && value !== "—") {
      const small = document.createElement("small");
      small.textContent = " " + suffix;
      dd.append(small);
    }
    block.append(dt, dd);
    return block;
  }));
}

function table(el, headers, rows) {
  const body = el.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    if (row.active) tr.className = "active";
    row.values.forEach((text) => { tr.insertCell().textContent = text; });
  }
  const head = el.createTHead().insertRow();
  headers.forEach((text) => {
    const th = document.createElement("th"); th.scope = "col"; th.textContent = text; head.append(th);
  });
  const old = Array.from(el.tBodies);
  old.filter((candidate) => candidate !== body).forEach((candidate) => candidate.remove());
  if (el.tHead.rows.length > 1) el.tHead.deleteRow(0);
}

function mapFields(buffer, count) {
  const field = new Float32Array(buffer);
  const size = meta.latitude.length * meta.longitude.length;
  if (field.length !== size * count) throw new Error("格网长度不一致");
  return Array.from({ length: count }, (_, i) => field.subarray(i * size, (i + 1) * size));
}
const regionInfo = () => atlas.regions[state.region];
const currentIndex = () => atlas.months.indexOf(state.month);

function renderPoint() {
  if (!Number.isInteger(row)) return;
  if (!currentMap) {
    $("#point-values").replaceChildren();
    return;
  }
  const index = row * meta.longitude.length + col;
  $("#point-location").textContent = meta.longitude[col].toFixed(2) + "°E / " + meta.latitude[row].toFixed(2) + "°N";
  dl($("#point-values"), [
    [state.month > "2025-12" ? "当月条件预测" : "当月NEMURO模拟", number(currentMap[0][index]), "mg/m³"],
    ["当月卫星", number(currentMap[1][index]), "mg/m³"],
    ["差值", number(currentMap[2][index], 3, true), "mg/m³"],
    ["有效观测面积", percent(currentMap[3][index])],
  ]);
  if (pointSeries) plot($("#point-plot"), [
    { data: pointSeries.nemuro_chla, color: MODEL, dash: [4, 3] },
    { data: pointSeries.satellite_chla, color: OBS },
  ], atlas.months.map((value) => value.slice(0, 4)), { active: currentIndex(), unit: "mg/m³" });
}

function renderComparison() {
  const month = regionInfo().monthly[currentIndex()];
  const future = state.month > "2025-12";
  $("#comparison-date").textContent = dateText(state.month) + "　/　" + regionInfo().name + (future ? "　气候态驱动条件预测" : "　真实驱动条件回报");
  $("#export-month").href = "/api/export?" + new URLSearchParams({ month: state.month, region: state.region });
  $("#unavailable").hidden = !future;
  dl($("#metrics"), [
    ["配对格点面积", future ? "—" : percent(month.coverage)],
    ["空间 RMSE", number(month.rmse), "mg/m³"],
    ["平均偏差", number(month.bias, 3, true), "mg/m³"],
    ["有效配对格点", month.cells ? month.cells.toLocaleString("zh-CN") : "—"],
  ]);
  $$(".chart-map").forEach((canvas, i) => map(canvas, currentMap?.[i], {
    kind: i === 2 ? "signed" : "chl", marker: true,
  }));
  renderPoint();
}

function renderEvaluation() {
  const region = regionInfo();
  $("#cycle-title").textContent = region.name + "季节循环";
  map($("#error-map"), errorMap, { kind: "error", limit: 1.5 });
  plot($("#cycle-plot"), [
    { data: region.cycle.map((v) => v.pisces), color: MODEL, dash: [4, 3] },
    { data: region.cycle.map((v) => v.satellite), color: OBS },
  ], region.cycle.map((v) => v.month + "月"), { unit: "mg/m³" });
  table($("#region-scores"), ["统计海区", "NEMURO 峰值月", "卫星峰值月", "NEMURO 振幅", "卫星振幅", "月 RMSE 中位数"],
    Object.entries(atlas.regions).map(([key, r]) => ({ active: key === state.region, values: [
      r.name, r.model_peak + " 月", r.satellite_peak + " 月", number(r.model_amplitude),
      number(r.satellite_amplitude), number(r.median_rmse),
    ] })));
}

function renderAnnual() {
  const region = regionInfo();
  const info = atlas.cases[state.which];
  const caseMonth = info.monthly.find((item) => item.month.startsWith(info.peak_month));
  const years = region.annual.filter((item) => item.year >= 2002 && item.year <= 2025);
  $("#annual-region").textContent = region.name + "年度距平";
  $("#annual-subtitle").textContent = "年度值基于 12 个有效月，每月配对格点面积达到本区 50%。";
  plot($("#annual-plot"), [
    { data: years.map((v) => v.pisces_anomaly), color: MODEL, dash: [4, 3] },
    { data: years.map((v) => v.satellite_anomaly), color: OBS },
  ], years.map((v) => String(v.year)), { zero: true, unit: "mg/m³",
    active: state.region === "transition" ? years.findIndex((v) => v.year === info.year) : -1 });
  $$("#case-buttons button").forEach((button) => button.setAttribute("aria-pressed", button.dataset.case === state.which));
  dl($("#case-metrics"), [
    ["年份", String(info.year)],
    ["卫星年度距平", number(info.anomaly, 3, true), "mg/m³"],
    ["NEMURO年度距平", number(info.model_anomaly, 3, true), "mg/m³"],
    ["最低月配对面积", percent(info.coverage)],
  ]);
  map($("#case-sat"), currentCase?.[0], { kind: "signed", limit: .5, region: "transition" });
  map($("#case-model"), currentCase?.[1], { kind: "signed", limit: .5, region: "transition" });
  $("#case-explanation").textContent = dateText(info.peak_month) + "的卫星距平为 " +
    number(info.peak, 3, true) + " mg/m³。下表给出该月及前一月的环境距平。";
  const [name, unit] = atlas.drivers[state.driver];
  plot($("#driver-plot"), [{ data: info.monthly.map((item) => item[state.driver]), color: "#176d70" }],
    info.monthly.map((_, i) => i + 1 + "月"), {
      zero: true, unit: name + " (" + unit + ")", active: Number(info.peak_month.slice(5)) - 1,
    });
  table($("#driver-table"), ["环境变量", "单位", "当月距平", "前一月距平", "同期 r", "前一月 r"],
    atlas.driver_diagnostics.correlations.map(({ field, same, lag }) => ({ active: field === state.driver, values: [
      ...atlas.drivers[field], number(caseMonth[field], 3, true), number(info.prior[field], 3, true),
      number(same, 2, true), number(lag, 2, true),
    ] })));
  const diagnostics = atlas.driver_diagnostics;
  const leaders = diagnostics.ablation.filter((v) => v.delta > 0.00005).sort((a, b) => b.delta - a.delta);
  const groupLabel = leaders[0]?.group.length > 1 ? "合并的营养盐组" : atlas.drivers[leaders[0]?.group[0]]?.[0];
  $("#driver-evidence").textContent = "相关使用 " + diagnostics.n +
    " 个共同有效月（2002–2019）。在 2002–2014 年拟合后，留出的 2015–2019 年共 " +
    diagnostics.n_holdout + " 个月，全变量 RMSE 为 " + number(diagnostics.rmse, 4) +
    " mg/m³，零距平参照为 " + number(diagnostics.zero_rmse, 4) + " mg/m³。" +
    (groupLabel ? "移除" + groupLabel + "后 RMSE 增加最多（+" + number(leaders[0].delta, 4) + " mg/m³）。" : "") +
    "这些结果用于判断关联和样本外信息。";
}

function render() {
  if (!atlas) return;
  map($("#locator"), null, { small: true });
  if (state.view === "comparison") renderComparison();
  if (state.view === "evaluation") renderEvaluation();
  if (state.view === "interannual") renderAnnual();
  if (state.view === "forecast") window.ForecastPanel?.render();
}

async function loadMonth() {
  const request = ++monthRequest;
  const month = state.month;
  try {
    if (!cachedMaps.has(month)) {
      const buffer = await fetchData("/api/map?month=" + encodeURIComponent(month), "arrayBuffer");
      cachedMaps.set(month, mapFields(buffer, 4));
      if (cachedMaps.size > 8) cachedMaps.delete(cachedMaps.keys().next().value);
    }
    if (request !== monthRequest || month !== state.month) return;
    currentMap = cachedMaps.get(month);
    status();
    render();
  } catch (error) { if (request === monthRequest) status("当月格网加载失败。请重新选择月份。"); }
}

function selectMonth(value) {
  const index = atlas.months.indexOf(value);
  if (index < 0) return;
  state.month = value;
  $("#month").value = value;
  $("#time-range").value = index;
  $("#previous").disabled = index === 0;
  $("#next").disabled = index === atlas.months.length - 1;
  currentMap = cachedMaps.get(value);
  if (!currentMap) status("正在加载NEMURO月场…");
  render();
  clearTimeout(monthTimer);
  monthTimer = setTimeout(loadMonth, 110);
}

async function selectPoint(j, i) {
  row = Math.max(0, Math.min(j, meta.latitude.length - 1));
  col = Math.max(0, Math.min(i, meta.longitude.length - 1));
  const request = ++pointRequest;
  pointSeries = null;
  const canvas = $("#point-plot");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  render();
  try {
    const series = await fetchData("/api/cell?" + new URLSearchParams({ row, col }));
    if (request !== pointRequest) return;
    pointSeries = series;
    render();
  } catch (error) { if (request === pointRequest) status("格点序列加载失败。请重新选取格点。"); }
}

async function selectCase(which) {
  const request = ++caseRequest;
  state.which = which;
  currentCase = null;
  render();
  try {
    const result = mapFields(await fetchData("/api/case?case=" + which, "arrayBuffer"), 2);
    if (request !== caseRequest) return;
    currentCase = result;
    render();
  } catch (error) { if (request === caseRequest) status("年度地图加载失败。请重新选择年份。"); }
}

function selectRegion(value) {
  state.region = value;
  $$("#region-buttons button").forEach((button) => button.setAttribute("aria-pressed", button.dataset.region === value));
  const [left, right, bottom, top] = regionInfo().bounds;
  $("#region-extent").textContent = left + "°–" + right + "°E / " + bottom + "°–" + top + "°N";
  render();
}

async function showView(view) {
  state.view = view;
  $$(".view").forEach((panel) => { panel.hidden = panel.id !== view; });
  $$("#region-controls").forEach((panel) => { panel.hidden = view === "notes" || view === "forecast"; });
  $(".layout").classList.toggle("forecasting", view === "forecast");
  $("#time-controls").hidden = view !== "comparison";
  $$("nav button").forEach((button) => {
    if (view === button.dataset.view) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  status();
  render();
  try {
    if (view === "evaluation" && !errorMap) {
      errorMap = mapFields(await fetchData("/api/error", "arrayBuffer"), 1)[0];
      render();
    }
    if (view === "interannual" && !currentCase) await selectCase(state.which);
    if (view === "forecast") window.ForecastPanel?.open();
  } catch (error) { status("长期格点误差加载失败。请重新打开分区评价。"); }
}

function makeButton(text, action) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = text;
  button.addEventListener("click", action);
  return button;
}

async function start() {
  try {
    [atlas, meta, land] = await Promise.all([fetchData("/atlas.json"), fetchData("/api/meta"), fetchData("/land.json")]);
  } catch (error) {
    status("图集数据加载失败。请检查本地服务并刷新。");
    return;
  }
  for (const [key, info] of Object.entries(atlas.regions)) {
    const button = makeButton(info.name, () => selectRegion(key));
    button.dataset.region = key;
    $("#region-buttons").append(button);
  }
  for (const [key, info] of Object.entries(atlas.cases)) {
    const button = makeButton((key === "high" ? "偏高年 " : "偏低年 ") + info.year, () => selectCase(key));
    button.dataset.case = key;
    $("#case-buttons").append(button);
  }
  for (const [key, [label]] of Object.entries(atlas.drivers)) {
    $("#driver-picker").add(new Option(label, key));
  }
  $("#driver-picker").value = state.driver;
  $("#driver-picker").addEventListener("change", (event) => { state.driver = event.target.value; renderAnnual(); });
  $("nav").addEventListener("click", (event) => {
    if (event.target.dataset.view) showView(event.target.dataset.view);
  });
  $("#month").addEventListener("change", (event) => selectMonth(event.target.value));
  $("#predict-point").addEventListener("click", () => {
    window.ForecastPanel?.setPoint(meta.longitude[col], meta.latitude[row], Number(state.month.slice(0, 4)));
    showView("forecast");
  });
  $("#time-range").addEventListener("input", (event) => selectMonth(atlas.months[Number(event.target.value)]));
  $("#previous").addEventListener("click", () => selectMonth(atlas.months[currentIndex() - 1]));
  $("#next").addEventListener("click", () => selectMonth(atlas.months[currentIndex() + 1]));
  $$(".chart-map").forEach((canvas) => {
    canvas.addEventListener("click", (event) => {
      const box = canvas.mapBox;
      if (!box) return;
      const lon = 120 + (event.offsetX - box.x) / box.w * 60;
      const lat = 55 - (event.offsetY - box.y) / box.h * 35;
      if (lon < 120 || lon > 180 || lat < 20 || lat > 55) return;
      selectPoint(Math.round((lat - 20) * 4), Math.round((lon - 120) * 4));
    });
    canvas.addEventListener("keydown", (event) => {
      const steps = { ArrowUp: [1, 0], ArrowDown: [-1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
      if (!(event.key in steps)) return;
      event.preventDefault();
      const [dj, di] = steps[event.key];
      selectPoint(row + dj, col + di);
    });
  });
  let resizeFrame;
  window.addEventListener("resize", () => {
    cancelAnimationFrame(resizeFrame);
    resizeFrame = requestAnimationFrame(render);
  });
  selectRegion("all");
  selectMonth(state.month);
  await selectPoint(meta.latitude.indexOf(34.5), meta.longitude.indexOf(144.5));
}

start();
