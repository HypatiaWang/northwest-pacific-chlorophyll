"""站点级叶绿素季节预测与 NEMURO 条件模拟。

方法：观测逐月气候态季节预报
  - 参考期固定 2002-2019（预注册，不含 2020-2025 任何信息）
  - 预测值 = 参考期同月卫星叶绿素均值；区间 = 参考期同月 P10/P90（历史变率，非置信区间）
  - 年际距平情景由用户显式设定，属于情景输入，不是模型预报
  - 2020-2025 若存在实测，仅用于回测对照，不参与预测构造

对照支路：NEMURO 条件预报（气候态驱动）
  - 2020 年起 sst/mld/par 用 2002-2019 逐月气候态替代，可外推到 2035
  - 属条件模拟，不是驱动场预报；仅作机制对照
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("NEMURO_REPO", HERE.parents[1]))
MODEL_DIR = REPO / "实验" / "NEMURO"
if not MODEL_DIR.is_dir() and "NEMURO_REPO" in os.environ:
    MODEL_DIR = REPO / "NEMURO独立首轮"
LAB = Path(os.environ.get("NEMURO_LAB", MODEL_DIR / "评估"))
sys.path.insert(0, str(MODEL_DIR))

try:
    from run_first_trial import SOURCE, prepare_drivers, simulation  # noqa: E402
    from nemuro_box import DEFAULT_VMAX_L, DEFAULT_ECOLOGY  # noqa: E402
    MODEL_IMPORT_OK = True
except Exception as exc:  # pragma: no cover
    SOURCE = str(REPO / "数据准备" / "验证产物" / "西北太平洋月网格.nc")
    MODEL_IMPORT_OK = False
    MODEL_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

REF_FIRST, REF_LAST = "2002", "2019"
BACKTEST_FIRST, BACKTEST_LAST = 2020, 2025
FORECAST_LAST_YEAR = 2035
GRID = {"lon_min": 120.0, "lon_max": 180.0, "lat_min": 20.0,
        "lat_max": 55.0, "step": 0.25}

SITES = [
    {"id": "T1", "name": "T1 中纬外海", "lon": 144.5, "lat": 34.5, "region": "mid"},
    {"id": "M1", "name": "M1 中纬北", "lon": 145.5, "lat": 38.5, "region": "mid"},
    {"id": "M2", "name": "M2 中纬南", "lon": 149.5, "lat": 32.5, "region": "mid"},
    {"id": "N1", "name": "N1 北部外海", "lon": 151.5, "lat": 44.5, "region": "north"},
    {"id": "N2", "name": "N2 北部东", "lon": 155.5, "lat": 39.5, "region": "north"},
    {"id": "W2", "name": "W2 西部陆架", "lon": 134.5, "lat": 30.5, "region": "west"},
    {"id": "S1", "name": "S1 副热带西", "lon": 146.5, "lat": 25.5, "region": "subtropical"},
    {"id": "S2", "name": "S2 副热带东", "lon": 154.5, "lat": 20.5, "region": "subtropical"},
]


@lru_cache(maxsize=4)
def sha256(path):
    p = Path(path)
    if not p.is_file():
        return None  # 交付包按项目设计不随附 350MB 数据，config 中如实返回 null
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _observation(point, first, last):
    block = point[["satellite_chla", "satellite_coverage"]].sel(
        time=slice(first, last)).load()
    obs = block.satellite_chla.where(
        (block.satellite_coverage >= .5) & (block.satellite_chla > 0))
    return pd.Series(np.asarray(obs.values, dtype=float),
                     index=pd.DatetimeIndex(block.time.values), name="satellite_chla")


@lru_cache(maxsize=512)
def load_point(lon, lat):
    """返回 (全时段观测, 驱动表, 驱动矩阵)；驱动不可用时后两者为 None。"""
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        point = ds.sel(longitude=lon, latitude=lat)
        obs_all = _observation(point, "1993", "2025")
        try:
            terms, driver = prepare_drivers(point, lat)
        except Exception:
            terms, driver = None, None
    return obs_all, terms, driver


def _daylight_fraction(lat, index):
    doy = np.asarray(index.dayofyear, dtype=float)
    decl = .409 * np.sin(2 * np.pi / 365 * (doy + 14) - 1.39)
    return np.arccos(np.clip(-np.tan(np.deg2rad(lat)) * np.tan(decl), -1, 1)) / np.pi


def _forecast_drivers(terms, driver, lat, end_year):
    """把 2020 年起物理驱动替换为历史气候态，并把时间轴外推到 end_year。"""
    hist = terms.loc[REF_FIRST:REF_LAST]
    clim = hist[["sst", "mld", "par"]].groupby(hist.index.month).mean()
    base = driver.copy()
    mask = np.asarray(terms.index.year >= 2020)
    months = terms.index.month[mask]
    for j, col in enumerate(["sst", "mld", "par"]):
        base[mask, j] = clim.loc[months, col].to_numpy()

    dates = terms.index
    if end_year > 2025:
        future = pd.date_range("2026-01-01", periods=(end_year - 2025) * 12, freq="MS")
        fm = future.month
        rows = np.zeros((len(future), driver.shape[1]))
        for j, col in enumerate(["sst", "mld", "par"]):
            rows[:, j] = clim.loc[fm, col].to_numpy()
        rows[:, 3] = _daylight_fraction(lat, future)
        monthly_boundary = {}
        for m in range(1, 13):
            i = int(np.where(terms.index.month == m)[0][0])
            monthly_boundary[m] = (driver[i, 4], driver[i, 5])
        rows[:, 4] = [monthly_boundary[m][0] for m in fm]
        rows[:, 5] = [monthly_boundary[m][1] for m in fm]
        rows[:, 6] = np.asarray(future.days_in_month, dtype=float)
        base = np.vstack([base, rows])
        dates = terms.index.append(future)
    return dates, base


def _locked_n1():
    p = MODEL_DIR / "结果" / "N1机制调参_验证期选型.json"
    sel = json.loads(p.read_text(encoding="utf-8"))["selected_parameters"]
    return (float(sel["vmax_large"]),
            tuple(float(sel[k]) for k in
                  ("vmax_small", "k_no3_small", "k_no3_large", "grazing_small")))


@lru_cache(maxsize=512)
def model_forecast(lon, lat, year, mode="N1"):
    """气候态驱动下 NEMURO 在目标年的逐月叶绿素；失败返回 None。"""
    if not MODEL_IMPORT_OK:
        return None
    obs_all, terms, driver = load_point(lon, lat)
    if terms is None or driver is None:
        return None
    try:
        if mode == "N0":
            vmax, eco = DEFAULT_VMAX_L, DEFAULT_ECOLOGY
        else:
            vmax, eco = _locked_n1()
        dates, drv = _forecast_drivers(terms, driver, lat, max(year, 2025))
        frame, _ = simulation(drv, dates, vmax, ecology=eco)
        chl = frame["chlorophyll"]
        sub = chl[chl.index.year == year].sort_index()
        if len(sub) != 12:
            return None
        return [float(v) for v in sub.to_numpy()]
    except Exception:
        return None


def _safe_percentile(values, q):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if len(v) else None


def _metric(pred, obs):
    p = np.asarray(pred, dtype=float)
    o = np.asarray(obs, dtype=float)
    ok = np.isfinite(p) & np.isfinite(o)
    if ok.sum() == 0:
        return None
    d = p[ok] - o[ok]
    return {
        "n": int(ok.sum()),
        "rmse": float(np.sqrt((d ** 2).mean())),
        "mae": float(np.abs(d).mean()),
        "bias": float(d.mean()),
        "pred_peak_month": int(np.nanargmax(np.where(np.isfinite(p), p, -np.inf)) + 1),
        "obs_peak_month": int(np.nanargmax(np.where(np.isfinite(o), o, -np.inf)) + 1),
        "pred_amplitude": float(np.nanmax(p) - np.nanmin(p)),
        "obs_amplitude": float(np.nanmax(o) - np.nanmin(o)),
    }


def forecast(lon, lat, year, anomaly=0.0, include_model=True, model_mode="N1"):
    obs_all, terms, _ = load_point(lon, lat)
    hist = obs_all.loc[REF_FIRST:REF_LAST]
    by_month = {m: hist[hist.index.month == m].to_numpy() for m in range(1, 13)}
    clim = np.array([np.nanmean(by_month[m]) if len(by_month[m]) else np.nan
                     for m in range(1, 13)])
    p10 = np.array([_safe_percentile(by_month[m], 10) for m in range(1, 13)])
    p90 = np.array([_safe_percentile(by_month[m], 90) for m in range(1, 13)])
    if not np.isfinite(clim).all():
        return {"ok": False, "error": "该格点在参考期缺少有效卫星观测，无法生成气候态预测。"}

    pred = clim + anomaly
    p10 = p10 + anomaly
    p90 = p90 + anomaly

    obs_year = None
    if BACKTEST_FIRST <= year <= BACKTEST_LAST:
        obs_year = obs_all[obs_all.index.year == year]
    obs = [None] * 12
    if obs_year is not None:
        for m in range(1, 13):
            v = obs_year[obs_year.index.month == m]
            obs[m - 1] = float(v.iloc[0]) if len(v) and np.isfinite(v.iloc[0]) else None

    model = None
    if include_model and MODEL_IMPORT_OK:
        model = model_forecast(lon, lat, year, model_mode)

    months = [{"month": m, "pred": float(pred[m - 1]),
               "p10": None if p10[m - 1] is None else float(p10[m - 1]),
               "p90": None if p90[m - 1] is None else float(p90[m - 1]),
               "obs": obs[m - 1],
               "model": None if model is None else model[m - 1]}
              for m in range(1, 13)]

    metrics = _metric(pred, obs) if any(v is not None for v in obs) else None
    model_metrics = _metric(model, obs) if model is not None and any(
        v is not None for v in obs) else None
    return {
        "ok": True, "lon": float(lon), "lat": float(lat), "year": int(year),
        "reference_period": f"{REF_FIRST}-{REF_LAST}", "anomaly": float(anomaly),
        "is_backtest": BACKTEST_FIRST <= year <= BACKTEST_LAST,
        "months": months, "metrics": metrics,
        "model_metrics": model_metrics,
        "model_available": model is not None,
        "model_mode": model_mode,
        "n_reference_years": int(hist.index.year.nunique()),
    }


def config():
    bench = {}
    try:
        d = json.loads((LAB / "气候态基线_结论.json").read_text(encoding="utf-8"))
        bench["observation_climatology"] = float(
            d["summary"]["site_equal_mean_rmse"]["climatology_monthly"])
    except Exception:
        pass
    try:
        d = json.loads((LAB / "预报能力_结论.json").read_text(encoding="utf-8"))
        r = d["summary"]["site_equal_mean_rmse"]
        bench["forecast_n1"] = float(r["forecast_N1"])
        bench["hindcast_bc"] = float(r["hindcast_BC"])
    except Exception:
        pass
    return {
        "ok": True,
        "sites": SITES, "grid": GRID,
        "reference_period": f"{REF_FIRST}-{REF_LAST}",
        "backtest_period": [BACKTEST_FIRST, BACKTEST_LAST],
        "forecast_year_range": [BACKTEST_FIRST, FORECAST_LAST_YEAR],
        "data_source": str(SOURCE), "data_sha256": sha256(SOURCE),
        "model_available": MODEL_IMPORT_OK,
        "model_error": None if MODEL_IMPORT_OK else MODEL_IMPORT_ERROR,
        "benchmark": bench,
        "method": {
            "primary": "观测逐月气候态季节预报（参考期 2002-2019 同月均值）",
            "interval": "参考期同月 P10/P90，为历史变率范围，不是统计置信区间",
            "anomaly": "用户设定的年际距平情景，属情景输入，不是模型输出",
            "model": "NEMURO 气候态驱动条件预报，2020 年起物理驱动取历史逐月气候态，仅作机制对照",
            "backtest": "2020-2025 实测只用于回测显示，不参与预测构造",
            "limitation": "不预测年际异常；当前最准的季节预报基线仍是观测气候态本身",
        },
    }
