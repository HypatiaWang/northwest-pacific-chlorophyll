"""西北太平洋叶绿素季节预测台（本地 Web 服务）。

启动： python app.py
打开： http://127.0.0.1:8788/
校验： python app.py --check-lock

服务从本仓库读取数据、模型和评估结果。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

import service

ROOT = Path(__file__).resolve().parent
LOCK_PATH = ROOT / "预测服务_配置锁定.json"
app = Flask(__name__)
app.json.ensure_ascii = False


@app.after_request
def add_cors(response):
    """允许界面方从独立端口/独立前端调用本接口。"""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


def lock_payload():
    cfg = service.config()
    return {
        "reference_period": cfg["reference_period"],
        "backtest_period": cfg["backtest_period"],
        "forecast_year_range": cfg["forecast_year_range"],
        "data_sha256": cfg["data_sha256"],
        "grid": cfg["grid"],
        "sites": [{"id": s["id"], "lon": s["lon"], "lat": s["lat"]} for s in cfg["sites"]],
        "method": cfg["method"],
    }


def write_lock():
    payload = lock_payload()
    LOCK_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def check_lock():
    if not LOCK_PATH.exists():
        print("LOCK_MISSING")
        return 1
    saved = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    current = lock_payload()
    bad = [k for k in current if saved.get(k) != current[k]]
    print("LOCK_OK" if not bad else "LOCK_MISMATCH: " + ", ".join(bad))
    return 0 if not bad else 1


def warmup():
    """把 numba JIT 与 350MB 数据指纹代价移到启动阶段。

    界面方首个请求不再承担约 10.8s 冷启动；8 个预设站点 2026 年含模型
    结果一并预积分，切换站点时仍为热态。缓存上限 512 覆盖 8 站点 × 16 年
    × 2 口径的全部组合。
    """
    t0 = time.perf_counter()
    ready = 0
    try:
        service.config()
        for s in service.SITES:
            r = service.forecast(s["lon"], s["lat"], 2026, include_model=True)
            if r.get("ok") and r.get("model_available"):
                ready += 1
    except Exception as exc:
        print(f"WARMUP_WARN {type(exc).__name__}: {exc}", flush=True)
    return time.perf_counter() - t0, ready


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"ok": True, "service": "chlorophyll-forecast-console"})


@app.route("/api/config")
def api_config():
    try:
        return jsonify(service.config())
    except Exception as exc:
        return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), 500


@app.route("/api/forecast")
def api_forecast():
    try:
        lon = float(request.args.get("lon", 144.5))
        lat = float(request.args.get("lat", 34.5))
        year = int(request.args.get("year", 2026))
        anomaly = float(request.args.get("anomaly", 0.0))
        include_model = request.args.get("include_model", "1") not in ("0", "false", "False")
        model_mode = request.args.get("model_mode", "N1")
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "经纬度、年份或距平参数格式不正确"}), 400

    g = service.GRID
    step = g["step"]
    if not (g["lon_min"] <= lon <= g["lon_max"] and g["lat_min"] <= lat <= g["lat_max"]):
        return jsonify({"ok": False, "error": "经纬度超出数据网格范围（120–180°E，20–55°N）"}), 400
    for name, value in (("经度", lon), ("纬度", lat)):
        if abs(value / step - round(value / step)) > 1e-6:
            return jsonify({"ok": False, "error": f"{name}须为 {step}° 网格点上的值"}), 400
    lon = round(lon / step) * step
    lat = round(lat / step) * step
    if not (service.BACKTEST_FIRST <= year <= service.FORECAST_LAST_YEAR):
        return jsonify({"ok": False,
                        "error": f"目标年份须在 2020–{service.FORECAST_LAST_YEAR} 之间"}), 400
    if abs(anomaly) > 0.5:
        return jsonify({"ok": False, "error": "年际距平情景超出 ±0.5 mg/m³ 范围"}), 400
    if model_mode not in ("N0", "N1"):
        model_mode = "N1"

    try:
        result = service.forecast(lon, lat, year, anomaly=anomaly,
                                  include_model=include_model, model_mode=model_mode)
        if not result.get("ok"):
            return jsonify(result), 400
        return jsonify(result)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), 500


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-lock", action="store_true")
    ap.add_argument("--write-lock", action="store_true")
    ap.add_argument("--no-warmup", action="store_true", help="跳过启动预热，仅调试用")
    ap.add_argument("--host", default=os.environ.get("NEMURO_HOST", "127.0.0.1"),
                    help="监听地址；同一机器不同端口用默认 127.0.0.1，跨机器设 0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("NEMURO_PORT", "8788")))
    args = ap.parse_args()
    if args.check_lock:
        raise SystemExit(check_lock())
    if args.write_lock:
        write_lock()
        print("LOCK_WRITTEN")
        raise SystemExit(0)
    if not args.no_warmup:
        secs, ready = warmup()
        print(f"WARMUP_OK {secs:.1f}s  含模型预热站点 {ready}/8", flush=True)
    print(f"SERVICE_READY http://{args.host}:{args.port}  (warmup 完成后方可对接)", flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
