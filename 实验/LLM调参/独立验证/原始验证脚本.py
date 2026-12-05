"""Lock a new site per region before opening held-out Chl-a values."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

from candidate import CODE, PARAMS, REPO, core, lock, parameters, sha256
import numpy as np
import pandas as pd
import xarray as xr

OUT = REPO / ".archive" / "LLM调参汇报图表" / "独立验证"
SITE_LOCK = OUT / "独立格点与评分锁定.json"
REGIONS = (
    ("IW", "西缘带", 120, 135, 20, 55, 132.5, 35.5),
    ("IS", "副热带外海", 135, 180, 20, 30, 161.5, 24.5),
    ("IT", "中纬外海", 135, 180, 30, 42, 151.5, 38.5),
    ("IN", "北部外海", 135, 180, 42, 55, 167.5, 49.5),
)


def write_json(path, payload, mode="w"):
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def known_sites(svc):
    coords = {(float(s["lon"]), float(s["lat"])) for s in svc.SITES}

    def add(lon, lat):
        if (isinstance(lon, (int, float)) and isinstance(lat, (int, float))
                and 120 <= lon <= 180 and 20 <= lat <= 55):
            coords.add((float(lon), float(lat)))

    def visit(node):
        if isinstance(node, dict):
            add(node.get("longitude", node.get("lon")), node.get("latitude", node.get("lat")))
            for key, item in node.items():
                if key.lower() in {"coordinate", "coordinates", "lonlat", "location", "point"}:
                    if isinstance(item, list) and len(item) == 2:
                        add(*item)
                visit(item)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    archived = REPO / ".archive" / "整理前_1b4b765" / "完整交付包_20261203"
    for directory in (REPO / "实验" / "NEMURO", archived / "04_实验与评估",
                      archived / "01_模型代码" / "NEMURO独立首轮"):
        for path in sorted(directory.rglob("*.json")):
            visit(json.loads(path.read_text(encoding="utf-8-sig")))
    return sorted(coords)


def distance_km(lon, lat, other_lon, other_lat):
    dlat = np.deg2rad(lat - other_lat)
    dlon = np.deg2rad(lon - other_lon)
    a = np.sin(dlat / 2)**2 + np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(other_lat)) * np.sin(dlon / 2)**2
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def select(svc):
    existing = known_sites(svc)
    selections = []
    with xr.open_dataset(svc.SOURCE, engine="h5netcdf") as dataset:
        ocean = dataset.ocean.to_numpy().astype(bool)
        lat_all, lon_all = np.meshgrid(dataset.latitude, dataset.longitude, indexing="ij")
        separation = np.min(
            [distance_km(lon_all, lat_all, lon, lat) for lon, lat in existing], axis=0)
        for code, region, west, east, south, north, anchor_lon, anchor_lat in REGIONS:
            valid = (ocean & (separation >= 200) & (lon_all >= west) & (lon_all < east)
                     & (lat_all >= south) & (lat_all < north))
            j, i = np.where(valid)
            target_dist = distance_km(lon_all[j, i], lat_all[j, i], anchor_lon, anchor_lat)
            for k in np.lexsort((lon_all[j, i], lat_all[j, i], target_dist)):
                row, col = j[k], i[k]
                point = dataset.isel(latitude=row, longitude=col)
                lon, lat = float(point.longitude), float(point.latitude)
                coverage = point.satellite_coverage.sel(time=slice("2020", "2025")).to_numpy()
                enough = np.isfinite(coverage) & (coverage >= .5)
                if enough.sum() < 60 or min(np.bincount(np.arange(72)[enough] % 12, minlength=12)) < 3:
                    continue
                try:
                    svc.prepare_drivers(point, lat)
                except ValueError:
                    continue
                selections.append({"id": code, "region": region, "lon": lon, "lat": lat,
                                   "coverage_months": int(enough.sum()),
                                   "nearest_documented_site_km": float(separation[row, col])})
                break
            else:
                raise ValueError(f"无符合预先规则的格点：{region}")
    frozen = {
        "frozen_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "method": "四海区按预先指定锚点的地理距离选择最近合格海洋格点。距项目已登记的开发、诊断或评估点至少 200 km。只读取驱动变量和卫星覆盖率；至少 60 个月覆盖率达 50%，且每个自然月不少于 3 次。地理距离相同按纬度、经度升序。",
        "anchors": [{"id": r[0], "lon": r[6], "lat": r[7]} for r in REGIONS],
        "known_site_coordinates_excluded": existing,
        "selected_sites": selections,
        "forecast_protocol": "2020–2025 同期真实环境驱动的历史重建；共享月格网和 2002–2014 营养盐边界。卫星有效掩膜为覆盖率不低于 50% 且浓度大于零。",
        "metrics": ["有效配对月份", "RMSE", "多年同月平均峰值月", "偏差", "季节振幅"],
        "source_sha256": lock()["source_sha256"],
        "parameter_lock_sha256": sha256(PARAMS),
        "selector_sha256": sha256(__file__),
        "scored_period": ["2020", "2025"],
        "comparison": ["N0", "N1", CODE],
    }
    write_json(SITE_LOCK, frozen, "x")
    print("SITES_LOCKED", json.dumps(selections, ensure_ascii=False), flush=True)


def evaluate(svc):
    from run_first_trial import metrics, observation

    frozen = json.loads(SITE_LOCK.read_text(encoding="utf-8"))
    assert frozen["source_sha256"] == sha256(svc.SOURCE)
    assert frozen["parameter_lock_sha256"] == sha256(PARAMS)
    assert frozen["selector_sha256"] == sha256(__file__)
    summary, monthly = [], []
    with xr.open_dataset(svc.SOURCE, engine="h5netcdf") as dataset:
        for site in frozen["selected_sites"]:
            point = dataset.sel(longitude=site["lon"], latitude=site["lat"])
            terms, drivers = svc.prepare_drivers(point, site["lat"])
            obs = observation(point, *frozen["scored_period"])
            keep = obs.dropna().index
            for model in frozen["comparison"]:
                vmax, eco = parameters(model)
                row = dict(site, model=model, n=int(len(keep)))
                try:
                    frame, checks = svc.simulation(drivers, terms.index, vmax, ecology=eco)
                    prediction = frame.chlorophyll.reindex(obs.index)
                    assert np.isfinite(prediction.reindex(keep)).all()
                    values = metrics(prediction.reindex(keep), obs.reindex(keep))
                    assert values["n"] == len(keep)
                    row.update(values, **checks)
                    row["status"] = "ok" if checks["spinup_state_change"] < 1e-5 else "spinup_unconverged"
                    monthly.append(pd.DataFrame({"month": obs.index, "observed": obs.values,
                                                 "predicted": prediction.values,
                                                 "mod_chl_used": obs.notna().values,
                                                 "site": site["id"], "model": model}))
                except (ValueError, ArithmeticError) as error:
                    row.update(status="failed", error=str(error))
                print(site["id"], model, row["status"], row.get("rmse"), flush=True)
                summary.append(row)
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / "独立验证逐点指标.csv", encoding="utf-8-sig", index=False)
    if monthly:
        pd.concat(monthly).to_csv(OUT / "独立验证逐月对照.csv", encoding="utf-8-sig", index=False)
    scores = frame[frame.status == "ok"].pivot(index="id", columns="model", values="rmse")
    complete = scores.dropna().index.tolist()
    result = {
        "scored_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "site_lock_sha256": sha256(SITE_LOCK),
        "parameter_lock_sha256": sha256(PARAMS),
        "total_simulations": len(frame),
        "successful_simulations": int(frame.status.eq("ok").sum()),
        "all_three_models_evaluable_at": complete,
        "equal_site_rmse": scores.loc[complete].mean().to_dict() if complete else {},
        "scores": json.loads(frame.to_json(orient="records", force_ascii=False)),
    }
    write_json(OUT / "独立验证结果.json", result)
    print("VALIDATION_COMPLETE", result["equal_site_rmse"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["lock", "run"])
    action = parser.parse_args().action
    OUT.mkdir(exist_ok=True)
    svc = core()
    if action == "lock":
        select(svc)
    else:
        evaluate(svc)


if __name__ == "__main__":
    main()

