"use strict";

window.ForecastPanel = (() => {
  let result = null, configPromise, requestId = 0, controller;
  const message = (text, error = false) => {
    $("#forecast-status").textContent = text;
    $("#forecast-status").classList.toggle("error", error);
  };
  function busy(value) {
    $$("#forecast-form input, #forecast-form select, #forecast-run").forEach(el => { el.disabled = value; });
    $("#forecast-run").textContent = value ? "正在计算…" : "生成预测";
  }
  function render() {
    if (!result || $("#forecast").hidden) return;
    const m = result.months;
    plot($("#forecast-plot"), [
      { data: m.map(v => v.model), color: "#af6131" },
      { data: m.map(v => v.pred), color: MODEL, dash: [4, 3] },
      { data: m.map(v => v.obs), color: OBS },
    ], m.map(v => v.month + "月"), {unit: "mg/m³", band: {low: m.map(v => v.p10), high: m.map(v => v.p90)}});
  }
  function show(data) {
    result = data;
    $("#forecast-results").hidden = false;
    $("#forecast-export").disabled = false;
    $("#forecast-location").textContent = `${data.year}年　${data.lon.toFixed(2)}°E / ${data.lat.toFixed(2)}°N`;
    const summary = data.summary || {};
    dl($("#forecast-metrics"), [
      ["NEMURO年均浓度", number(summary.model_mean), "mg/m³"],
      ["NEMURO回测RMSE", number(data.model_metrics?.rmse), "mg/m³"],
      ["季节基线回测RMSE", number(data.metrics?.rmse), "mg/m³"],
      ["实测配对月份", data.metrics ? String(data.metrics.n) : "—"],
    ]);
    table($("#forecast-months"), ["月份", "NEMURO条件模拟", "季节基线", "历史P10", "历史P90", "卫星实测"],
      data.months.map(v => ({values: [v.month + "月", number(v.model, 4), number(v.pred, 4), number(v.p10, 4), number(v.p90, 4), number(v.obs, 4)]})));
    $("#forecast-warning").textContent = data.model_warning || (data.is_backtest
      ? "机制模型使用气候态驱动回测，与地图中的真实驱动历史模拟口径不同。"
      : "该年份无卫星实测，回测误差显示“—”。情景距平只作用于季节基线。") ;
    message(data.model_available ? `已完成${data.model_mode}条件模拟。参考期${data.reference_period}。`
      : "季节基线已生成；未显示机制模型结果。");
    render();
  }
  async function run(event) {
    event?.preventDefault();
    if (!$("#forecast-form").reportValidity()) return;
    const id = ++requestId;
    controller?.abort();
    controller = new AbortController();
    const params = new URLSearchParams({
      lon: $("#forecast-lon").value, lat: $("#forecast-lat").value,
      year: $("#forecast-year").value, anomaly: $("#forecast-anomaly").value,
      model_mode: $("#forecast-mode").value, include_model: $("#forecast-include").checked ? "1" : "0",
    });
    busy(true);
    $("#forecast-results").hidden = true;
    $("#forecast-export").disabled = true;
    message("正在读取驱动并生成12个月结果，请稍候。");
    try {
      const response = await fetch("/api/forecast?" + params, {signal: controller.signal});
      const data = await response.json();
      if (id !== requestId) return;
      if (!response.ok || !data.ok) throw new Error(data.error || "预测服务暂不可用");
      show(data);
    } catch (error) {
      if (id === requestId) { result = null; message(error.message, true); }
    } finally {
      if (id === requestId) {
        busy(false);
      }
    }
  }
  function setPoint(lon, lat, year = 2026) {
    controller?.abort();
    requestId++;
    busy(false);
    result = null;
    $("#forecast-results").hidden = true;
    $("#forecast-export").disabled = true;
    $("#forecast-lon").value = lon;
    $("#forecast-lat").value = lat;
    $("#forecast-site").value = "custom";
    $("#forecast-year").value = String(year >= 2020 && year <= 2035 ? year : 2026);
    message("已选取地图格点，点击“生成预测”查看结果。");
  }
  function initialize() {
    for (let year = 2020; year <= 2035; year++) {
      $("#forecast-year").add(new Option(year + (year <= 2025 ? "年（回测）" : "年"), year));
    }
    $("#forecast-year").value = "2026";
    $("#forecast-form").addEventListener("submit", run);
    $("#forecast-site").addEventListener("change", (event) => {
      const option = event.target.selectedOptions[0];
      if (option.dataset.lon) {
        $("#forecast-lon").value = option.dataset.lon;
        $("#forecast-lat").value = option.dataset.lat;
      }
    });
    for (const id of ["forecast-lon", "forecast-lat"]) {
      $("#" + id).addEventListener("input", () => { $("#forecast-site").value = "custom"; });
    }
    $("#forecast-export").addEventListener("click", () => {
      if (!result) return;
      const rows = [["year", "month", "longitude", "latitude", "model_mode", "parameter_lock_sha256", "nemuro_mg_m3", "seasonal_baseline_mg_m3", "historical_p10", "historical_p90", "satellite_mg_m3", "reference_period", "scenario_anomaly"]];
      for (const m of result.months) rows.push([result.year, m.month, result.lon, result.lat, result.model_mode,
        result.parameter_lock_sha256, m.model, m.pred, m.p10, m.p90, m.obs, result.reference_period, result.anomaly]);
      const csv = rows.map(r => r.map(v => v == null ? "" : String(v)).join(",")).join("\r\n");
      const url = URL.createObjectURL(new Blob(["\uFEFF", csv], {type: "text/csv;charset=utf-8"}));
      const link = document.createElement("a"); link.href = url;
      link.download = `nemuro-${result.model_mode}-${result.lon}-${result.lat}-${result.year}.csv`;
      link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }
  async function open() {
    if (!configPromise) configPromise = fetchData("/api/config").then(config => {
      if (!config.ok) throw new Error(config.error);
      for (const site of config.sites) {
        const option = new Option(site.name, site.id);
        option.dataset.lon = site.lon; option.dataset.lat = site.lat;
        $("#forecast-site").add(option);
      }
    }).catch(error => { configPromise = null; message("站点配置加载失败：" + error.message, true); });
    await configPromise;
    render();
  }
  initialize();
  return {open, render, setPoint};
})();
