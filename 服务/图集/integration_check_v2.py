"""模拟交互端（独立端口前端）对我方模型图集做真实 HTTP 端到端联调。

覆盖：静态资源、CORS 预检、元数据、历史月/预测月格网、格点序列、
CSV 导出、误差/案例地图、参数异常、口径文案与控件范围、契约字段一致性。
"""

import csv
import gzip
import io
import json
import os
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = os.environ.get("NEMURO_ATLAS_BASE", "http://127.0.0.1:8766")
ORIGIN = "http://localhost:5173"
CELLS = 141 * 241
CHECKS = []
KEY = {}


def request(path, method="GET"):
    req = urllib.request.Request(BASE + path, method=method,
                                 headers={"Origin": ORIGIN})
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def body(status, headers, raw):
    if headers.get("Content-Encoding") == "gzip":
        raw = gzip.decompress(raw)
    return raw


def check(name, ok, detail=""):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    print(("  PASS  " if ok else "  FAIL  ") + name + (("  | " + str(detail)) if detail else ""))
    return bool(ok)


def f32_layers(raw, count):
    values = struct.unpack("<%df" % (CELLS * count), raw)
    return [values[i * CELLS:(i + 1) * CELLS] for i in range(count)]


def finite(values):
    return sum(1 for v in values if v == v and abs(v) != float("inf"))


def main():
    print("BASE =", BASE, " ORIGIN =", ORIGIN)
    print("-" * 72)

    # --- 静态资源与口径文案 ---
    s, h, raw = request("/")
    html = body(s, h, raw).decode("utf-8")
    check("首页 200", s == 200, "HTTP %d" % s)
    check("首页年份范围含预测段", "1993–2035" in html)
    check("月份输入框扩展到 2035-12", 'max="2035-12"' in html)
    check("时间滑块扩展到 515", 'max="515"' in html)
    check("首页已去除 PISCES 回报措辞", "PISCES 回报" not in html)
    check("首页标识我方模型", "我方模型预测" in html)
    check("首页含预测段提示", "2026 年 1 月起为预测段" in html)

    s, h, raw = request("/atlas.js")
    js = body(s, h, raw).decode("utf-8")
    check("atlas.js 200 且口径已改", s == 200 and "我方模型峰值月" in js)
    check("atlas.js 预测段缺测提示生效", 'state.month <= "2025-12"' in js)
    for asset in ("/atlas.css", "/land.json"):
        s, _, _ = request(asset)
        check("静态资源 " + asset, s == 200, "HTTP %d" % s)

    # --- CORS ---
    s, h, _ = request("/api/meta", method="OPTIONS")
    check("OPTIONS 预检 204", s == 204, "HTTP %d" % s)
    check("预检返回 Allow-Origin: *",
          h.get("Access-Control-Allow-Origin") == "*", h.get("Access-Control-Allow-Origin"))
    s, h, _ = request("/api/meta")
    check("GET 响应带 CORS 头", h.get("Access-Control-Allow-Origin") == "*")

    # --- 元数据 ---
    s, h, raw = request("/api/meta")
    meta = json.loads(body(s, h, raw))
    check("/api/meta 200", s == 200)
    check("月份轴 516 月", len(meta["months"]) == 516, len(meta["months"]))
    check("月份轴范围 1993-01 ~ 2035-12",
          meta["months"][0] == "1993-01" and meta["months"][-1] == "2035-12",
          [meta["months"][0], meta["months"][-1]])
    check("网格 141 x 241", len(meta["latitude"]) == 141 and len(meta["longitude"]) == 241)
    check("统计海区 5 个", len(meta["regions"]) == 5, list(meta["regions"]))

    s, h, raw = request("/atlas.json")
    atlas = json.loads(body(s, h, raw))
    check("/atlas.json 200 且 months 516", s == 200 and len(atlas["months"]) == 516)
    check("regions[].monthly 长度 516",
          all(len(v["monthly"]) == 516 for v in atlas["regions"].values()))
    check("regions[].annual 截断至 2025",
          all(max(r["year"] for r in v["annual"]) <= 2025 for v in atlas["regions"].values()))
    check("regions[].cycle 长度 12",
          all(len(v["cycle"]) == 12 for v in atlas["regions"].values()))
    check("cases 完整", set(atlas.get("cases", {})) == {"high", "low"},
          {k: v["year"] for k, v in atlas.get("cases", {}).items()})
    check("字段结构沿用（pisces/pisces_anomaly）",
          all("pisces" in v["cycle"][0] and "pisces_anomaly" in v["annual"][0]
              for v in atlas["regions"].values()))

    # --- 历史月与预测月格网 ---
    hist = request("/api/map?month=2022-04")
    raw = body(hist[0], hist[1], hist[2])
    check("历史月 /api/map 200", hist[0] == 200)
    check("历史月格网长度 = 4 层 x 141 x 241", len(raw) == CELLS * 4 * 4, len(raw))
    layers = f32_layers(raw, 4)
    check("历史月模型层有效", finite(layers[0]) > 10000, finite(layers[0]))
    check("历史月卫星层有效", finite(layers[1]) > 10000, finite(layers[1]))
    check("历史月差值层有效", finite(layers[2]) > 10000, finite(layers[2]))

    fut = request("/api/map?month=2030-04")
    raw_f = body(fut[0], fut[1], fut[2])
    check("预测月 /api/map 200", fut[0] == 200)
    check("预测月格网长度一致", len(raw_f) == len(raw), len(raw_f))
    layers_f = f32_layers(raw_f, 4)
    check("预测月模型层有效", finite(layers_f[0]) > 10000, finite(layers_f[0]))
    check("预测月卫星层全缺测", finite(layers_f[1]) == 0, finite(layers_f[1]))
    check("预测月差值层全缺测", finite(layers_f[2]) == 0, finite(layers_f[2]))
    check("模型层为同一季节场（2022-04 == 2030-04）",
          all(a == b or (a != a and b != b) for a, b in zip(layers[0], layers_f[0])))
    KEY["model_layer_finite_fraction"] = round(finite(layers[0]) / CELLS, 4)

    # --- 格点序列（T1: 144.5E / 34.5N -> row 58 / col 98）---
    s, h, raw = request("/api/cell?row=58&col=98")
    series = json.loads(body(s, h, raw))
    check("/api/cell 200", s == 200)
    check("格点序列字段沿用", set(series) == {"pisces_chla", "satellite_chla", "satellite_coverage"},
          list(series))
    check("三条序列长度 516", all(len(v) == 516 for v in series.values()),
          {k: len(v) for k, v in series.items()})
    model_tail = series["pisces_chla"][396:]
    obs_tail = series["satellite_chla"][396:]
    check("预测段模型值有效", all(v is not None for v in model_tail), model_tail[:3])
    check("预测段卫星值为 null", all(v is None for v in obs_tail))
    KEY["T1_2026_model_mean"] = round(sum(series["pisces_chla"][396:408]) / 12, 4)
    KEY["T1_2026_jan_model"] = round(series["pisces_chla"][396], 6)

    # --- CSV 导出 ---
    s, h, raw = request("/api/export?month=2030-04&region=all")
    text = body(s, h, raw).decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    check("预测月 CSV 200", s == 200)
    check("CSV 列名已改为 model_mg_m3", "model_mg_m3" in rows[0], rows[0][:6])
    check("CSV 不含旧 pisces 列名", not any("pisces" in c for c in rows[0]))
    check("预测月 CSV 有数据行", len(rows) > 100, len(rows) - 1)

    s, h, raw = request("/api/export?month=2022-04&region=all")
    text_h = body(s, h, raw).decode("utf-8-sig")
    check("历史月 CSV 200 且可导出", s == 200 and len(text_h.splitlines()) > 100)

    # --- 误差图与案例图 ---
    for path, count, label in (("/api/error", 1, "误差图"),
                               ("/api/case?case=high", 2, "偏高年案例图"),
                               ("/api/case?case=low", 2, "偏低年案例图")):
        s, h, raw = request(path)
        raw = body(s, h, raw)
        check(label + " 200 且形状正确",
              s == 200 and len(raw) == CELLS * count * 4, len(raw))

    # --- 参数异常 ---
    for path, label in (("/api/map?month=2036-01", "越界月份"),
                        ("/api/cell?row=999&col=0", "越界格点"),
                        ("/api/case?case=bad", "非法案例"),
                        ("/api/export?month=2022-04&region=bad", "非法海区")):
        s, h, _ = request(path)
        check(label + " 返回 400", s == 400, "HTTP %d" % s)
        check(label + " 仍带 CORS 头", h.get("Access-Control-Allow-Origin") == "*")

    # --- 逐月样例 ---
    sample = HERE / "联调_v2_逐月样例.csv"
    with sample.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["月份", "我方模型预测(mg/m3)", "卫星实测(mg/m3)", "类型"])
        for k, month in enumerate(atlas["months"]):
            if 2020 <= int(month[:4]) <= 2027:
                w.writerow([month,
                            "" if series["pisces_chla"][k] is None else round(series["pisces_chla"][k], 5),
                            "" if series["satellite_chla"][k] is None else round(series["satellite_chla"][k], 5),
                            "预测段" if k >= 396 else "回测段"])

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    report = {
        "base": BASE, "origin": ORIGIN,
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed,
                    "all_passed": failed == 0},
        "key_values": KEY,
        "checks": CHECKS,
        "artifacts": ["联调结果_v2.json", "联调_v2_逐月样例.csv"],
    }
    (HERE / "联调结果_v2.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-" * 72)
    print("RESULT %d/%d passed, %d failed" % (passed, len(CHECKS), failed))
    print(json.dumps(KEY, ensure_ascii=False))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
