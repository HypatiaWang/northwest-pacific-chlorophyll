"""Verify the derived grid, reference solver, metrics, and demo data contracts."""
import csv
import gzip
import io
import json
import sys
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
import xarray as xr

import forecast_api
import server
from candidate import CODE, EXPERIMENT, NAME, PARAMS, ROOT, core, lock, parameters, sha256

REPORT = ROOT / "results" / "nemuro" / "接入验收.json"
REFERENCE = EXPERIMENT / "独立验证"
CHECKS = []


def check(name, condition, detail=None):
    CHECKS.append({"name": name, "pass": bool(condition), "detail": detail})
    print("PASS" if condition else "FAIL", name, detail if detail is not None else "", flush=True)


def request(base, route, query=None):
    url = base + route
    if query:
        url += "?" + urlencode(query)
    with urlopen(url, timeout=40) as response:
        data = response.read()
        return gzip.decompress(data) if response.headers.get("Content-Encoding") == "gzip" else data


def local_checks():
    fingerprint = sha256(PARAMS)
    build = json.loads((server.RESULTS / "构建记录.json").read_text(encoding="utf-8"))
    atlas = json.loads(server.ASSETS["/atlas.json"].read_text(encoding="utf-8"))
    verification = json.loads((REFERENCE / "独立验证结果.json").read_text(encoding="utf-8"))
    sites = json.loads((REFERENCE / "独立格点与评分锁定.json").read_text(encoding="utf-8"))["selected_sites"]
    comparison = pd.read_csv(REFERENCE / "独立验证逐月对照.csv")
    meta = server.metadata()
    check("独立验证、构建记录和地图的参数指纹一致",
          verification["parameter_lock_sha256"] == build["parameter_lock_sha256"]
          == meta["model"]["parameter_lock_sha256"] == fingerprint)
    check("构建记录保存全量 LLM 参数及正确的原始数据指纹",
          build["model_code"] == CODE and build["source_sha256"] == lock()["source_sha256"]
          and build["parameters"] == {"vmax_large": parameters()[0], "ecology": list(parameters()[1])})
    check("8 个预设站点的逐格求解内核与原始求解器一致",
          len(build["kernel_verification"]) == 8
          and max(row["max_absolute_difference"] for row in build["kernel_verification"]) < 1e-9)
    check("地图时间轴、网格和派生统计一致",
          len(meta["latitude"]) == 141 and len(meta["longitude"]) == 241
          and atlas["months"] == meta["months"] and len(meta["months"]) == 408
          and meta["months"][0] == "2002-01" and meta["months"][-1] == "2035-12")
    with server.nc() as ds:
        ocean = ds.ocean.values.astype(bool)
        valid = ds.model_valid.values.astype(bool)
        model = ds.nemuro_chla.values
        check("有效格点存在且不包含陆地，叶绿素有限且非负",
              valid.sum() > 0 and not (valid & ~ocean).any()
              and np.isfinite(model[:, valid]).all() and (model[:, valid] >= 0).all()
              and np.isnan(model[:, ~valid]).all(),
              {"valid_cells": int(valid.sum()), "complete_forcing_cells": build["valid_input_cells"]})
        check("外推期的卫星观测、覆盖率和差值均为空",
              bool(ds.satellite_chla.sel(time=slice("2026", "2035")).isnull().all())
              and bool(ds.satellite_coverage.sel(time=slice("2026", "2035")).isnull().all())
              and np.isnan(server.monthly(meta["months"].index("2026-04"))[2]).all())
        errs = {}
        for site in sites:
            grid = ds.nemuro_chla.sel(longitude=site["lon"], latitude=site["lat"], time=slice("2020", "2025")).values
            station = comparison[(comparison.site == site["id"]) & (comparison.model == CODE)].sort_values("month")
            assert grid.shape == (len(station),) and np.isfinite(grid).all()
            errs[site["id"]] = float(np.max(np.abs(grid - station.predicted.to_numpy())))
        check("四个独立格点的历史地图值与逐站验证结果相同", max(errs.values()) < 1e-5, errs)
        del model

    svc = core()
    site = sites[-1]
    lon, lat = site["lon"], site["lat"]
    _, terms, driver = svc.load_point(lon, lat)
    dates, forcing = svc._forecast_drivers(terms, driver, lat, 2035)
    vmax, eco = parameters()
    result, _ = svc.simulation(forcing, dates, vmax, ecology=eco)
    for year in (2024, 2026, 2035):
        values = forecast_api.forecast({"lon": [str(lon)], "lat": [str(lat)], "year": [str(year)]})
        reference = result.chlorophyll.loc[str(year)].values
        data = [m["model"] for m in values["months"]]
        error = float(np.max(np.abs(np.array(data) - reference)))
        check(f"{year} 站点条件模拟和原求解器一致", values["ok"]
              and values["model_mode"] == CODE and values["parameter_lock_sha256"] == fingerprint
              and len(data) == 12 and error < 1e-5, error)
        if year == 2024:
            check("回测有卫星配对和模型误差",
                  values["is_backtest"] and values["model_metrics"]["n"] > 0
                  and any(m["obs"] is not None for m in values["months"]))
        else:
            with server.nc() as ds:
                grid = ds.nemuro_chla.sel(longitude=lon, latitude=lat, time=str(year)).values
            check(f"{year} 外推站点与地图一致且无卫星误差",
                  np.array_equal(grid, np.asarray(data)) and values["metrics"] is None
                  and values["model_metrics"] is None and all(m["obs"] is None for m in values["months"]))

    month = "2024-04"
    index = meta["months"].index(month)
    rows = list(csv.DictReader(io.StringIO(server.cell_csv(index, month, "all").decode("utf-8-sig"))))
    paired = [r for r in rows if r["used_for_metrics"] == "1"]
    area = np.array([float(row["cell_area_km2"]) for row in paired])
    diff = np.array([float(row["model_minus_satellite_mg_m3"]) for row in paired])
    rmse = float(np.sqrt(np.average(diff**2, weights=area)))
    chart = atlas["regions"]["all"]["monthly"][index]["rmse"]
    check("历史导出的版本和面积加权 RMSE 与图集一致",
          bool(rows) and all(r["model_version"] == CODE and r["parameter_lock_sha256"] == fingerprint for r in rows)
          and abs(rmse - chart) < 1e-5, {"csv_rmse": rmse, "atlas_rmse": chart, "n": len(paired)})
    check("年度观测对照截止于 2025 年",
          all(r["year"] <= 2025 for region in atlas["regions"].values() for r in region["annual"]))
    for key, val in (("model_mode", "N1"), ("lon", "nan"), ("year", "2036")):
        try:
            forecast_api.forecast({key: [val]})
        except ValueError:
            check(f"拒绝无效输入 {key}={val}", True)
        else:
            check(f"拒绝无效输入 {key}={val}", False)


def http_checks(base):
    fingerprint = sha256(PARAMS)
    home = request(base, "/").decode("utf-8")
    check("浏览器首页展示 LLM 候选并默认选择锁定参数",
          "NEMURO LLM 候选" in home and '<option value="LLM-R2">LLM 第二轮锁定参数</option>' in home
          and ">NEMURO N1</span>" not in home)
    live = json.loads(request(base, "/api/meta"))
    check("在线图集版本等于本地构建", live["model"]["code"] == CODE
          and live["model"]["parameter_lock_sha256"] == fingerprint)
    for month in ("2024-04", "2026-04"):
        binary = request(base, "/api/map", {"month": month})
        expected = server.monthly(live["months"].index(month)).tobytes()
        check(f"{month} 页面地图接口与重建网格一致", binary == expected)
    data = json.loads(request(base, "/api/forecast", {"lon": 167.5, "lat": 49.5, "year": 2026}))
    check("在线站点端点默认返回 12 个月 LLM 曲线",
          data["model_available"] and len(data["months"]) == 12 and data["model_mode"] == CODE
          and data["parameter_lock_sha256"] == fingerprint and data["model_metrics"] is None)
    csv_data = request(base, "/api/export", {"month": "2024-04", "region": "transition"})
    rows = list(csv.DictReader(io.StringIO(csv_data.decode("utf-8-sig"))))
    check("在线导出携带 LLM 版本和锁定指纹",
          bool(rows) and all(r["model_version"] == CODE and r["parameter_lock_sha256"] == fingerprint for r in rows))


def main():
    local_checks()
    if len(sys.argv) == 2:
        http_checks(sys.argv[1])
    record = {"model": NAME, "passed": sum(c["pass"] for c in CHECKS),
              "total": len(CHECKS), "checks": CHECKS}
    REPORT.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f'{record["passed"]}/{record["total"]} passed')
    return 0 if record["passed"] == record["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
