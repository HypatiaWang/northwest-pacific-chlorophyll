"""模型/算法侧对接示例（给界面方参考，可直接运行）。

演示两种调用方式，返回结构完全一致：
  A. Python 直调 service.py —— 适合同学侧同为 Python 服务
  B. HTTP 调用 /api/*    —— 适合前后端分离或任意语言

运行： python integration_example.py
本脚本只读数据与模型，不写文件、不修改仓库。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import urllib.parse
import urllib.request

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import service  # noqa: E402

BASE = os.environ.get("NEMURO_BASE", "http://127.0.0.1:8788").rstrip("/")


def show(title, result):
    print(f"\n=== {title} ===")
    if not result.get("ok"):
        print("调用失败：", result.get("error"))
        return
    m = result["metrics"]
    print(f"站点 ({result['lon']}, {result['lat']})  目标年 {result['year']}"
          f"  参考期 {result['reference_period']}  回测={result['is_backtest']}")
    print(f"预测年均 {sum(x['pred'] for x in result['months']) / 12:.4f} mg/m³")
    if m:
        print(f"回测 RMSE {m['rmse']:.4f}  预测峰月 {m['pred_peak_month']}  "
              f"实测峰月 {m['obs_peak_month']}")
    mm = result["model_metrics"]
    if mm:
        print(f"机制模型对照 RMSE {mm['rmse']:.4f}（条件模拟，不作预报发布）")
    print("前 3 月：", json.dumps(
        [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()}
         for x in result["months"][:3]], ensure_ascii=False))


def direct_call():
    """方式 A：直接调用算法层，无需启动服务。"""
    cfg = service.config()
    print("=== 方式 A：Python 直调 ===")
    print(f"参考期 {cfg['reference_period']}  站点 {len(cfg['sites'])} 个  "
          f"机制模型可用={cfg['model_available']}")
    print("8 站点基准 RMSE：", {k: round(v, 4) for k, v in cfg["benchmark"].items()})
    return service.forecast(144.5, 34.5, 2024, anomaly=0.0,
                            include_model=True, model_mode="N1")


def http_call():
    """方式 B：HTTP 接口；服务未启动时给出明确提示。"""
    q = urllib.parse.urlencode({"lon": 144.5, "lat": 34.5, "year": 2026,
                                "anomaly": 0.0, "include_model": 1,
                                "model_mode": "N1"})
    try:
        with urllib.request.urlopen(f"{BASE}/api/forecast?{q}", timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "error": f"HTTP 服务未启动或不可达：{exc}；"
                                      f"请先运行 python app.py（端口 8788）"}


if __name__ == "__main__":
    show("方式 A：Python 直调（T1 / 2024 回测）", direct_call())
    show("方式 B：HTTP 调用（T1 / 2026 外推）", http_call())
    print("\n对接细节见 API_CONTRACT.json；口径约束以其中 protocol_constraints 为准。")
