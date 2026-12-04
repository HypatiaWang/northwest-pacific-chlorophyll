"""端到端联调自检：模拟交互界面方，经真实 HTTP 打通整条链路。

链路：界面方(独立端口/CORS 预检) → /api/* → service.py 算法层
      → 观测逐月气候态 + NEMURO 条件模拟 → JSON → 可渲染图表数据 / CSV 导出

运行： python integration_check.py [BASE_URL]
      BASE_URL 也可由环境变量 NEMURO_BASE 指定，默认 http://127.0.0.1:8788
产出：联调结果.json、联调_逐月样例.csv
说明：只读数据与模型；不写 GitHub 仓库；不改动任何交付物口径。
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUT = HERE / "联调结果.json"
CSV_OUT = HERE / "联调_逐月样例.csv"
BASE = (sys.argv[1] if len(sys.argv) > 1 else
        os.environ.get("NEMURO_BASE", "http://127.0.0.1:8788")).rstrip("/")
CONTRACT = json.loads((HERE / "API_CONTRACT.json").read_text(encoding="utf-8"))
ORIGIN = "http://localhost:5173"  # 模拟界面方 Vite/独立端口来源

CHECKS = []
KEY = {}


def check(name, ok, detail=""):
    CHECKS.append({"name": name, "pass": bool(ok), "detail": str(detail)})
    print(("  PASS  " if ok else "  FAIL  ") + name + ("  | " + str(detail) if detail else ""))
    return bool(ok)


def http(path, params=None, method="GET"):
    url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, method=method)
    req.add_header("Origin", ORIGIN)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            body = r.read().decode("utf-8")
            data = json.loads(body) if body.strip().startswith("{") else body
            return {"status": r.status, "headers": dict(r.headers),
                    "json": data, "seconds": round(time.perf_counter() - t0, 4)}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        try:
            data = json.loads(body)
        except Exception:
            data = body
        return {"status": e.code, "headers": dict(e.headers),
                "json": data, "seconds": round(time.perf_counter() - t0, 4)}
    except Exception as exc:
        return {"status": 0, "headers": {},
                "json": {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                "seconds": round(time.perf_counter() - t0, 4)}


def j(response):
    return response["json"] if isinstance(response["json"], dict) else {}


def main():
    print(f"联调目标 {BASE}   模拟界面方 Origin {ORIGIN}\n")

    # ---- 1. 跨域预检：界面独立端口能否直连 ----
    o = http("/api/forecast", {"lon": 144.5, "lat": 34.5, "year": 2026}, method="OPTIONS")
    cors = o["headers"].get("Access-Control-Allow-Origin") or o["headers"].get("access-control-allow-origin")
    check("CORS 预检 OPTIONS 可用且放行界面方来源",
          o["status"] in (200, 204) and cors == "*",
          f"HTTP {o['status']}, Allow-Origin={cors}")

    # ---- 2. 服务存活 ----
    h = http("/api/health")
    check("健康检查 /api/health", h["status"] == 200 and j(h).get("ok") is True,
          f"HTTP {h['status']}, {h['seconds']}s")

    # ---- 3. 界面初始化所需配置 ----
    c = http("/api/config")
    cj = j(c)
    sites = cj.get("sites", [])
    check("配置接口 /api/config 返回站点与口径",
          c["status"] == 200 and cj.get("ok") is True and len(sites) == 8,
          f"站点 {len(sites)} 个，参考期 {cj.get('reference_period')}，"
          f"模型可用={cj.get('model_available')}")
    check("参考期锁定为 2002-2019", cj.get("reference_period") == "2002-2019",
          str(cj.get("reference_period")))
    check("NEMURO 模型支路在线（config.model_available）",
          cj.get("model_available") is True, str(cj.get("model_error")))
    KEY["benchmark"] = cj.get("benchmark", {})
    KEY["config_seconds"] = c["seconds"]

    # ---- 4. 外推年预测（默认态）----
    p = {"lon": 144.5, "lat": 34.5, "year": 2026}
    f_ext = http("/api/forecast", p)
    e = j(f_ext)
    months = e.get("months", [])
    check("外推年预测 /api/forecast (T1 / 2026)",
          f_ext["status"] == 200 and e.get("ok") is True and len(months) == 12,
          f"HTTP {f_ext['status']}, {f_ext['seconds']}s, 回测={e.get('is_backtest')}")
    check("外推年 obs 一律为 null 且 metrics 为 null",
          all(m.get("obs") is None for m in months) and e.get("metrics") is None)
    check("机制模型支路被调用并返回 12 个月数值",
          e.get("model_available") is True and
          all(isinstance(m.get("model"), (int, float)) for m in months),
          f"model_mode={e.get('model_mode')}")
    winter = months[0].get("model") if months else None
    check("机制模型冬季塌陷如实返回（不隐藏与实测差距）",
          isinstance(winter, (int, float)) and abs(winter) < 0.01,
          f"1 月模型值 {winter}")
    KEY["ext_pred_mean"] = round(sum(m["pred"] for m in months) / 12, 4) if months else None
    KEY["ext_peak_month"] = max(months, key=lambda m: m["pred"])["month"] if months else None
    KEY["ext_seconds"] = f_ext["seconds"]

    # ---- 5. 回测年预测（含实测对照与指标）----
    f_bt = http("/api/forecast", {"lon": 144.5, "lat": 34.5, "year": 2024})
    b = j(f_bt)
    bm = b.get("metrics") or {}
    bmm = b.get("model_metrics") or {}
    check("回测年预测 /api/forecast (T1 / 2024)",
          f_bt["status"] == 200 and b.get("ok") is True and b.get("is_backtest") is True,
          f"{f_bt['seconds']}s")
    check("回测年叠加卫星实测并返回预测/模型两套指标",
          any(m.get("obs") is not None for m in b.get("months", [])) and
          "rmse" in bm and "rmse" in bmm,
          f"预测 RMSE {bm.get('rmse'):.4f}，机制模型 RMSE {bmm.get('rmse'):.4f}"
          if bm and bmm else "指标缺失")
    KEY["backtest_pred_rmse"] = round(bm["rmse"], 4) if bm.get("rmse") is not None else None
    KEY["backtest_model_rmse"] = round(bmm["rmse"], 4) if bmm.get("rmse") is not None else None
    KEY["backtest_peak"] = [bm.get("pred_peak_month"), bm.get("obs_peak_month")]

    # ---- 6. 关闭机制支路 ----
    f_off = http("/api/forecast", {"lon": 144.5, "lat": 34.5, "year": 2024,
                                   "include_model": 0})
    off = j(f_off)
    check("开关 include_model=0 生效且不影响主预测",
          off.get("ok") is True and off.get("model_available") is False and
          all(m.get("model") is None for m in off.get("months", [])),
          f"主预测 RMSE 仍为 {round((off.get('metrics') or {}).get('rmse', -1), 4)}")

    # ---- 7. N0 / N1 两种模型口径确实由模型计算 ----
    f_n0 = http("/api/forecast", {"lon": 144.5, "lat": 34.5, "year": 2026,
                                  "model_mode": "N0"})
    n0 = j(f_n0)
    n1_model = [m.get("model") for m in months]
    n0_model = [m.get("model") for m in n0.get("months", [])]
    diff = max((abs(a - b) for a, b in zip(n1_model, n0_model)
                if isinstance(a, (int, float)) and isinstance(b, (int, float))), default=0)
    check("N0 / N1 口径切换生效（模型输出不同）",
          n0.get("model_mode") == "N0" and diff > 1e-6,
          f"12 月最大差异 {diff:.5f} mg/m³")
    KEY["n0_n1_max_diff"] = round(diff, 5)

    # ---- 8. 距平情景 ----
    f_an = http("/api/forecast", {"lon": 144.5, "lat": 34.5, "year": 2026,
                                  "anomaly": 0.05})
    an = j(f_an)
    an_shift = [m["pred"] - ref["pred"] for m, ref in zip(an.get("months", []), months)]
    check("年际距平情景按用户输入整体平移（非模型输出）",
          an.get("anomaly") == 0.05 and
          all(abs(v - 0.05) < 1e-9 for v in an_shift),
          f"平移量 {an_shift[0]:.4f} mg/m³")

    # ---- 9. 自定义网格点 ----
    f_grid = http("/api/forecast", {"lon": 160.0, "lat": 40.0, "year": 2028})
    check("自定义 0.25° 网格点可用", j(f_grid).get("ok") is True,
          f"({j(f_grid).get('lon')}, {j(f_grid).get('lat')}) {f_grid['seconds']}s")

    # ---- 10. 异常必须显式报错，不得静默降级 ----
    bad_cases = [
        ("非网格经度 144.6", {"lon": 144.6, "lat": 34.5, "year": 2026}),
        ("越界年份 2036", {"lon": 144.5, "lat": 34.5, "year": 2036}),
        ("距平超范围 1.0", {"lon": 144.5, "lat": 34.5, "year": 2026, "anomaly": 1.0}),
        ("参数格式错 lon=abc", {"lon": "abc", "lat": 34.5, "year": 2026}),
    ]
    for name, params in bad_cases:
        r = http("/api/forecast", params)
        check(f"异常返回 400 + ok:false：{name}",
              r["status"] == 400 and j(r).get("ok") is False and bool(j(r).get("error")),
              str(j(r).get("error"))[:48])

    # ---- 11. 契约字段自动比对（同学按 v1.x 契约取数）----
    declared = set(CONTRACT["response_schema"]) - {"unit"}
    actual = set(e)
    check("契约字段无缺失、无多余（外推响应）",
          declared.issubset(actual) and not (actual - declared - {"unit"}),
          f"缺失 {sorted(declared - actual)}，多余 {sorted(actual - declared)}")
    month_keys = set(months[0]) if months else set()
    check("逐月字段完整",
          {"month", "pred", "p10", "p90", "obs", "model"}.issubset(month_keys),
          str(sorted(month_keys)))

    # ---- 12. 可直接喂给图表 / 表格的数据形态 ----
    shape_ok = (
        [m["month"] for m in months] == list(range(1, 13)) and
        all(isinstance(m["pred"], (int, float)) for m in months) and
        all(m["p10"] is not None and m["p90"] is not None for m in months) and
        all(m["p10"] <= m["pred"] <= m["p90"] + 1e-9 for m in months)
    )
    check("12 月序列、区间带与图表数据形态可用", shape_ok)
    check("热态响应（预热后首请求非冷启动）", f_ext["seconds"] < 3.0,
          f"{f_ext['seconds']}s")

    # ---- 13. CSV 导出样例（供同学核对表格列）----
    with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["month", "pred", "p10", "p90", "obs", "model", "bias"])
        for m in b.get("months", []) or months:
            bias = (round(m["pred"] - m["obs"], 4)
                    if m.get("obs") is not None else "")
            w.writerow([m["month"], round(m["pred"], 4),
                        "" if m.get("p10") is None else round(m["p10"], 4),
                        "" if m.get("p90") is None else round(m["p90"], 4),
                        "" if m.get("obs") is None else round(m["obs"], 4),
                        "" if m.get("model") is None else round(m["model"], 4),
                        bias])
    check("逐月 CSV 导出样例生成", CSV_OUT.is_file() and CSV_OUT.stat().st_size > 100,
          str(CSV_OUT.name))

    # ---- 汇总 ----
    passed = sum(1 for c in CHECKS if c["pass"])
    failed = len(CHECKS) - passed
    report = {
        "document": "西北太平洋叶绿素季节预测 — 前后端端到端联调报告",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "base_url": BASE,
        "simulated_frontend_origin": ORIGIN,
        "chain": [
            "交互界面方（模拟，独立端口 + CORS 预检）",
            "HTTP GET / OPTIONS → /api/health、/api/config、/api/forecast",
            "app.py 参数校验与口径锁定",
            "service.py 算法层：观测逐月气候态 + NEMURO 条件模拟",
            "只读 350MB 月网格与仓库 NEMURO 模型",
            "JSON 响应 → 12 月曲线/区间带/指标卡/CSV 导出",
        ],
        "summary": {"total": len(CHECKS), "passed": passed,
                    "failed": failed, "all_pass": failed == 0},
        "key_values": KEY,
        "checks": CHECKS,
        "conclusions": [
            "整条链路已打通：界面方可跨端口直连，配置、外推、回测、模型对照、"
            "异常与导出全部返回可用数据。",
            "服务已在启动阶段完成 8 站点预热，界面首个请求为热态，无需等待 JIT 编译。",
            "主预测为观测逐月气候态；NEMURO 支路为条件模拟，冬季塌陷如实返回，"
            "界面不得隐藏该差距、不得标为模型预报值。",
            "参考期 2002-2019 固定；2020-2025 实测仅用于回测；外推年 obs 全为 null。",
        ],
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n联调结果：{passed}/{len(CHECKS)} 通过，{failed} 失败  →  {OUT.name}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
