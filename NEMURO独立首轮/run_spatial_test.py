"""Lock search finalists using development results, then open spatial holdouts."""

import hashlib
import json

from run_first_trial import OUT, SOURCE, metrics, observation, prepare_drivers, simulation
from run_parameter_search import DEFAULT, PARAMETERS, PROTOCOL
import numpy as np
import pandas as pd
import xarray as xr


LOCK = OUT / "空间测试前锁定参数.json"
START, END = "2020", "2025"


def lock_finalists():
    scores_path = OUT / "同预算参数搜索评价.csv"
    trace_path = OUT / "同预算参数搜索轨迹.csv"
    scores = pd.read_csv(scores_path)
    trace = pd.read_csv(trace_path)
    baseline = scores.loc[scores.method == "default"].set_index("site").validation_rmse
    finalists = {"default": dict(zip(PARAMETERS, DEFAULT.tolist()))}
    selected = {}
    for method in ("random", "bayes"):
        group = scores.loc[scores.method == method].copy()
        group["ratio"] = group.validation_rmse / group.site.map(baseline)
        ratios = group.groupby("seed").ratio.mean()
        seed = int(ratios.idxmin())
        candidates = trace[(trace.method == method) & (trace.seed == seed)]
        index = candidates.loss.idxmin()
        finalists[method] = {name: float(candidates.loc[index, name]) for name in PARAMETERS}
        selected[method] = {"seed": seed, "development_validation_rmse_ratio": float(ratios.loc[seed])}
    payload = {
        "selection": "Within each method, choose seed by site-equal 2015–2019 validation RMSE ratio",
        "test_years": [2020, 2025], "selected": selected, "finalists": finalists,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (PROTOCOL, scores_path, trace_path)},
    }
    if LOCK.exists():
        if json.loads(LOCK.read_text(encoding="utf-8")) != payload:
            raise ValueError("The development results or test protocol differ from the existing locked experiment")
    else:
        LOCK.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return finalists


def main():
    finalists = lock_finalists()
    doc = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    sites = [s for s in doc["sites"] if s["role"] == "spatial_test"]
    rows, series = [], []
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        for site in sites:
            point = ds.sel(longitude=site["lon"], latitude=site["lat"])
            forcing, values = prepare_drivers(point, site["lat"])
            dates = pd.DatetimeIndex(forcing.index)
            predicted = pd.DataFrame(index=dates)
            predicted["pisces"] = point.pisces_chla.sel(time=slice("2001", "2025")).load().values
            for method, candidate in finalists.items():
                params = [candidate[n] for n in PARAMETERS]
                model, _ = simulation(values, dates, params[0], ecology=tuple(params[1:]))
                predicted[method] = model.chlorophyll
            obs = observation(point, START, END)
            comparison = predicted.loc[START:END].assign(satellite_chla=obs).dropna()
            if len(comparison) < 48 or not np.isfinite(comparison.to_numpy()).all():
                raise ValueError(f"Insufficient matched observations at site {site['id']}")
            for method in predicted.columns:
                rows.append({"site": site["id"], "region": site["region"], "method": method,
                             **metrics(comparison[method], comparison.satellite_chla)})
            series.append(comparison.assign(site=site["id"]).rename_axis("month").reset_index())
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "空间留出测试指标.csv", index=False, encoding="utf-8-sig")
    pd.concat(series, ignore_index=True).to_csv(OUT / "空间留出测试逐月.csv", index=False, encoding="utf-8-sig")
    print(summary.pivot(index="site", columns="method", values="rmse").round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
