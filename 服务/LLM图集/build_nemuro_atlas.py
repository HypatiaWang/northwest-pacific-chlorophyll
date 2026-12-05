"""Build a real 0.25 degree NEMURO LLM-R2 grid; never interpolate site outputs.

Run from any directory: python 服务/LLM图集/build_nemuro_atlas.py
Uses the shared frozen LLM-R2 parameters and unchanged RK4 advance function.
Historical hindcasts use observed forcing; conditional forecasts branch at
2020-01 with 2002-2019 climatological physical forcing, as in service.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
from candidate import CODE, LEGACY_ATLAS, NAME, PARAMS, core, lock, parameters, solver_fingerprint
import numpy as np
import pandas as pd
import xarray as xr
from numba import njit

svc = core()
from nemuro_box import advance, CHLA_PER_N

OUT = ROOT / "data" / "nemuro_monthly.nc"
RESULTS = ROOT / "results" / "nemuro"
PROGRESS = ROOT / "data" / "nemuro_build_status.json"


@njit(nogil=True)
def branches(actual, conditional, vmax, eco):
    # This is integrate()'s initialization and spin-up, with the same monthly
    # advance function and tolerances. Only the post-2019 state is forked.
    state = np.array([.25, .2, .08, .08, .04, actual[0, 4], .12,
                      .3, .4, actual[0, 5], .3])
    depth = actual[11, 1]
    change = 0.0
    cycles = 0
    for cycle in range(50):
        before = state.copy()
        for i in range(12):
            state, _, _, _, _ = advance(state, depth, actual[i], vmax, 60., .125, False, eco)
            depth = actual[i, 1]
        change = np.max(np.abs(state - before))
        cycles = cycle + 1
        if cycle >= 7 and change < 1e-5:
            break
    hist = np.empty(300)
    pred = np.full(420, np.nan)
    minimum, residual = 1e10, 0.0
    for i in range(228):
        state, mean, _, low, error = advance(state, depth, actual[i], vmax, 60., .125, False, eco)
        depth = actual[i, 1]
        hist[i] = CHLA_PER_N * (mean[0] + mean[1])
        minimum, residual = min(minimum, low), max(residual, error)
    fork_state, fork_depth = state.copy(), depth
    for i in range(228, 300):
        state, mean, _, low, error = advance(state, depth, actual[i], vmax, 60., .125, False, eco)
        depth = actual[i, 1]
        hist[i] = CHLA_PER_N * (mean[0] + mean[1])
        minimum, residual = min(minimum, low), max(residual, error)
    state, depth = fork_state, fork_depth
    for i in range(228, 420):
        state, mean, _, low, error = advance(state, depth, conditional[i], vmax, 60., .125, False, eco)
        depth = conditional[i, 1]
        pred[i] = CHLA_PER_N * (mean[0] + mean[1])
        minimum, residual = min(minimum, low), max(residual, error)
    return hist, pred, np.array([minimum, residual, cycles, change])


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_status(**value):
    PROGRESS.parent.mkdir(exist_ok=True)
    temp = PROGRESS.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(PROGRESS)


def rebuild_statistics(dataset):
    sys.path.insert(0, str(LEGACY_ATLAS))
    import analyse
    analyse.RESULTS = RESULTS
    analyse.REFERENCE = ("2002", "2014")
    # The common coastline is versioned alongside the historical atlas.
    analyse.make_land = lambda: None

    def load_monthly():
        dates = pd.DatetimeIndex(dataset.time.values)
        fields = {"pisces_chla": dataset.nemuro_chla.values,
                  "satellite_chla": dataset.satellite_chla.values,
                  "satellite_coverage": dataset.satellite_coverage.values}
        with xr.open_dataset(svc.SOURCE, engine="h5netcdf") as source:
            for name in analyse.DRIVERS:
                fields[name] = source[name].reindex(time=dates).values
        return (dates, dataset.longitude.values, dataset.latitude.values,
                dataset.model_valid.values.astype(bool), fields)

    analyse.load_monthly = load_monthly
    analyse.main()
    atlas_file = RESULTS / "atlas.json"
    atlas = json.loads(atlas_file.read_text(encoding="utf-8"))
    atlas["model"] = {"name": NAME, "code": CODE, "parameter_lock_sha256": digest(PARAMS), "historical_end": "2025-12",
                      "forecast_start": "2026-01", "regional_validation": "四个独立格点的检验见单独报告；全域精度尚未验证"}
    for region in atlas["regions"].values():
        region["annual"] = [x for x in region["annual"] if x["year"] <= 2025]
    atlas_file.write_text(json.dumps(atlas, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 4) // 2)))
    args = parser.parse_args()
    started = time.perf_counter()
    vmax, eco = parameters()
    if digest(svc.SOURCE) != lock()["source_sha256"]:
        raise ValueError("The source grid has changed since the parameters were locked.")
    if solver_fingerprint() != lock()["solver_sha256"]:
        raise ValueError("The solver has changed since the parameters were locked.")
    dates = pd.date_range("2001-01-01", "2035-12-01", freq="MS")
    with xr.open_dataset(svc.SOURCE, engine="h5netcdf") as ds:
        source = ds.sel(time=slice("2001", "2025"))
        lon, lat = ds.longitude.values.copy(), ds.latitude.values.copy()
        ocean = ds.ocean.values.astype(bool)
        fields = {k: source[k].values.astype("float64") for k in ("sst", "mld", "par", "no3", "si")}
    shape = ocean.shape
    valid = ocean.copy()
    for name, a in fields.items():
        valid &= np.isfinite(a).all(axis=0)
        if name == "mld":
            valid &= (a > 0).all(axis=0)
        elif name != "sst":
            valid &= (a >= 0).all(axis=0)
    cells = np.argwhere(valid)
    hist = np.full((300, *shape), np.nan, dtype="float32")
    pred = np.full((420, *shape), np.nan, dtype="float32")
    checks_grid = np.full((4, *shape), np.nan, dtype="float64")
    reference = (dates[:300].year >= 2002) & (dates[:300].year <= 2014)
    physical_reference = (dates[:300].year >= 2002) & (dates[:300].year <= 2019)
    month = dates.month.to_numpy()
    decl = .409 * np.sin(2 * np.pi / 365 * (dates.dayofyear.to_numpy() + 14) - 1.39)
    daylight = np.arccos(np.clip(-np.tan(np.deg2rad(lat[:, None])) * np.tan(decl), -1, 1)) / np.pi
    indices = [np.flatnonzero((month[:300] == m) & reference) for m in range(1, 13)]
    physical_indices = [np.flatnonzero((month[:300] == m) & physical_reference) for m in range(1, 13)]

    def forcing(j, i):
        actual = np.empty((300, 7))
        conditional = np.empty((420, 7))
        for k, name in enumerate(("sst", "mld", "par")):
            a = fields[name][:, j, i]
            actual[:, k] = a
            clim = np.array([a[ix].mean() for ix in physical_indices])
            conditional[:, k] = clim[month - 1]
            conditional[:228, k] = a[:228]
        actual[:, 3] = daylight[j, :300]
        conditional[:, 3] = daylight[j]
        for k, name in ((4, "no3"), (5, "si")):
            a = fields[name][:, j, i]
            clim = np.array([a[ix].mean() for ix in indices])
            actual[:, k] = clim[month[:300] - 1]
            conditional[:, k] = clim[month - 1]
        actual[:, 6] = dates[:300].days_in_month
        conditional[:, 6] = dates.days_in_month
        return actual, conditional

    # Verify the branching kernel against the delivered solver at every
    # documented station, before applying it to any new grid cells.
    from nemuro_box import integrate
    verification = []
    for site in svc.SITES:
        j = int(np.flatnonzero(lat == site["lat"])[0])
        i = int(np.flatnonzero(lon == site["lon"])[0])
        actual, conditional = forcing(j, i)
        h, p, _ = branches(actual, conditional, vmax, eco)
        a, _, _ = integrate(actual, vmax, ecology=eco)
        b, _, _ = integrate(conditional, vmax, ecology=eco)
        error = max(float(np.max(np.abs(h - CHLA_PER_N * (a[:, 0] + a[:, 1])))),
                    float(np.max(np.abs(p[228:] - CHLA_PER_N * (b[228:, 0] + b[228:, 1])))))
        if error > 1e-9:
            raise ValueError(f"Branch solver differs at {site['id']}: {error}")
        verification.append({"site": site["id"], "max_absolute_difference": error})
    print("KERNEL_VERIFIED", verification, flush=True)

    def solve(cell):
        j, i = map(int, cell)
        a, c = forcing(j, i)
        try:
            h, p, check = branches(a, c, vmax, eco)
            good = (np.isfinite(h).all() and np.isfinite(p[228:]).all()
                    and check[0] >= -1e-8 and check[1] <= 1e-8
                    and check[3] < 1e-5)
            return j, i, h, p, check, bool(good)
        except (ValueError, ZeroDivisionError, OverflowError):
            return j, i, None, None, None, False

    failed = 0
    write_status(state="running", completed=0, total=len(cells), workers=args.workers)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, (j, i, h, p, check, good) in enumerate(pool.map(solve, cells), 1):
            if check is not None:
                checks_grid[:, j, i] = check
            if good:
                hist[:, j, i], pred[:, j, i] = h, p
            else:
                failed += 1
            if done % 500 == 0 or done == len(cells):
                elapsed = time.perf_counter() - started
                write_status(state="running", completed=done, total=len(cells), failed=failed,
                             elapsed_seconds=round(elapsed, 1))
                print(f"GRID {done}/{len(cells)} failed={failed} elapsed={elapsed:.1f}s", flush=True)
    del fields
    combined = pred.copy()
    combined[:300] = hist
    combined = combined[12:]
    dates = dates[12:]
    observed = np.full(combined.shape, np.nan, dtype="float32")
    coverage = observed.copy()
    with xr.open_dataset(svc.SOURCE, engine="h5netcdf") as ds:
        observed[:288] = ds.satellite_chla.sel(time=slice("2002", "2025")).values
        coverage[:288] = ds.satellite_coverage.sel(time=slice("2002", "2025")).values
    dataset = xr.Dataset({
        "nemuro_chla": (("time", "latitude", "longitude"), combined, {"units": "mg m-3"}),
        "nemuro_forecast": (("time", "latitude", "longitude"), pred[12:], {"units": "mg m-3"}),
        "satellite_chla": (("time", "latitude", "longitude"), observed),
        "satellite_coverage": (("time", "latitude", "longitude"), coverage),
        "ocean": (("latitude", "longitude"), ocean.astype("uint8")),
        "model_valid": (("latitude", "longitude"), np.isfinite(combined).all(axis=0).astype("uint8")),
    }, coords={"time": dates, "latitude": lat, "longitude": lon}, attrs={
        "model": NAME, "model_code": CODE, "parameter_lock_sha256": digest(PARAMS),
        "hindcast": "2002-2025 actual environmental forcing; no satellite Chl-a enters the solver",
        "forecast": "2026-2035 conditional simulation; physical forcing climatology 2002-2019, branch at 2020",
        "spatial_scope": "Candidate selected at eight development sites and transferred to the full grid for demonstration.",
        "parameters": json.dumps(dict(vmax_large=vmax, ecology=eco)),
        "source_sha256": digest(svc.SOURCE),
    })
    OUT.parent.mkdir(exist_ok=True)
    temp = OUT.with_suffix(".partial.nc")
    dataset.to_netcdf(temp, engine="h5netcdf", encoding={
        k: {"zlib": True, "complevel": 3} for k in dataset.data_vars})
    temp.replace(OUT)
    report = {"model": NAME, "model_code": CODE, "shape": list(combined.shape),
              "builder_sha256": digest(__file__),
              "solver_sha256": solver_fingerprint(),
              "parameter_lock_sha256": digest(PARAMS),
              "valid_input_cells": len(cells), "valid_model_cells": int(dataset.model_valid.values.sum()),
              "failed_or_unconverged": failed, "kernel_verification": verification,
              "source_sha256": dataset.attrs["source_sha256"], "output_sha256": digest(OUT),
              "parameters": {"vmax_large": vmax, "ecology": eco},
              "note": "八点开发期选出的 LLM 候选逐格独立积分。图集用于展示条件模拟，不能据此推断全域精度。"}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "构建记录.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    rebuild_statistics(dataset)
    write_status(state="complete", completed=len(cells), total=len(cells), failed=failed,
                 elapsed_seconds=round(time.perf_counter() - started, 1), output=OUT.relative_to(ROOT).as_posix())
    print("BUILD_COMPLETE", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
