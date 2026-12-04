"""Create atlas statistics and case maps from the versioned monthly NetCDF."""

import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import shapefile
from sklearn.linear_model import Ridge

import xarray as xr


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2] / "数据准备" / "验证产物" / "西北太平洋月网格.nc"
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
REFERENCE = ("1998", "2014")
DRIVER_REFERENCE = ("2002", "2014")
REGIONS = {
    "all": ("研究全区", (120, 180, 20, 55)),
    "west": ("西缘带", (120, 135, 20, 55)),
    "subtropical": ("副热带外海", (135, 180, 20, 30)),
    "transition": ("中纬外海", (135, 180, 30, 42)),
    "north": ("北部外海", (135, 180, 42, 55)),
}
DRIVERS = {
    "sst": ("近表层水温", "°C"),
    "mld": ("混合层深度", "m"),
    "sla": ("海表高度异常", "m"),
    "no3": ("硝酸盐", "mmol/m³"),
    "si": ("硅酸盐", "mmol/m³"),
    "po4": ("磷酸盐", "mmol/m³"),
    "par": ("PAR", "W/m²"),
}
GROUPS = [
    ("sst",), ("mld",), ("sla",), ("no3", "si", "po4"), ("par",)
]
CASE_REGION = "transition"


def load_monthly():
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        times = pd.DatetimeIndex(ds.time.values)
        lon, lat = ds.longitude.to_numpy(), ds.latitude.to_numpy()
        ocean = ds.ocean.to_numpy().astype(bool)
        fields = {name: ds[name].to_numpy() for name in
                  ["pisces_chla", "satellite_chla", "satellite_coverage", *DRIVERS]}
    return times, lon, lat, ocean, fields


def area_weights(lon, lat):
    lat_edges = np.clip(np.r_[lat[0] - .125, (lat[1:] + lat[:-1]) / 2, lat[-1] + .125], 20, 55)
    lon_edges = np.clip(np.r_[lon[0] - .125, (lon[1:] + lon[:-1]) / 2, lon[-1] + .125], 120, 180)
    return np.outer(np.diff(np.sin(np.deg2rad(lat_edges))), np.diff(np.deg2rad(lon_edges)))


def region_mask(key, lon, lat, ocean):
    _, (left, right, bottom, top) = REGIONS[key]
    x = (lon >= left) & ((lon < right) | (right == 180) & (lon == 180))
    y = (lat >= bottom) & ((lat < top) | (top == 55) & (lat == 55))
    return ocean & x[None, :] & y[:, None]


def series(field, weights, valid):
    keep = valid & np.isfinite(field)
    total = np.sum(np.where(keep, weights, 0), axis=(1, 2), dtype=np.float64)
    value = np.sum(np.where(keep, field, 0) * weights, axis=(1, 2), dtype=np.float64)
    mean = np.divide(value, total, out=np.full(len(value), np.nan), where=total > 0)
    return mean, total


def climate_anomaly(field, valid, dates, years):
    reference = (dates.year >= int(years[0])) & (dates.year <= int(years[1]))
    result = np.full_like(field, np.nan, dtype=np.float32)
    for month in range(1, 13):
        same = dates.month == month
        subset = field[reference & same]
        good = valid[reference & same] & np.isfinite(subset)
        count = good.sum(axis=0)
        climate = np.divide(
            np.where(good, subset, 0).sum(axis=0, dtype=np.float64), count,
            out=np.full(count.shape, np.nan), where=count >= 8
        )
        result[same] = np.where(valid[same], field[same] - climate, np.nan)
    return result


def annual_frame(monthly):
    paired = monthly[["pisces_anomaly", "satellite_anomaly"]].where(monthly["anomaly_coverage"] >= .50)
    result = paired.groupby(monthly.index.year).mean()
    count = paired.satellite_anomaly.groupby(monthly.index.year).count()
    result.loc[count != 12, :] = np.nan
    result["months"] = count
    result.index.name = "year"
    return result


def year_map(field, dates, year):
    layer = field[dates.year == year]
    good = np.isfinite(layer)
    count = good.sum(axis=0)
    return np.divide(np.where(good, layer, 0).sum(axis=0, dtype=np.float64), count,
                     out=np.full(count.shape, np.nan), where=count >= 9).astype("float32")


def holdout_rmse(features, columns):
    train, test = features.loc["2002":"2014"], features.loc["2015":"2019"]
    avg, spread = train[columns].mean(), train[columns].std().replace(0, 1)
    model = Ridge(alpha=10).fit((train[columns] - avg) / spread, train.target)
    predicted = model.predict((test[columns] - avg) / spread)
    return float(np.sqrt(np.mean((test.target - predicted) ** 2)))


def driver_diagnostics(drivers, satellite, dates):
    frame = pd.DataFrame(drivers, index=dates)
    frame["target"] = satellite
    for key in DRIVERS:
        frame[key + "_lag1"] = frame[key].shift(1)
    frame = frame.loc["2002":"2019"].dropna()
    names = [key + suffix for key in DRIVERS for suffix in ("", "_lag1")]
    all_rmse = holdout_rmse(frame, names)
    correlations = [{
        "field": key,
        "same": float(frame[key].corr(frame.target)),
        "lag": float(frame[key + "_lag1"].corr(frame.target)),
    } for key in DRIVERS]
    drop = []
    for group in GROUPS:
        remaining = [name for name in names if name.removesuffix("_lag1") not in group]
        rmse = holdout_rmse(frame, remaining)
        drop.append({"group": list(group), "rmse": rmse, "delta": rmse - all_rmse})
    test = frame.loc["2015":"2019"]
    baseline = float(np.sqrt(np.mean(test.target.to_numpy() ** 2)))
    return {"n": len(frame), "n_holdout": len(test), "years": [2002, 2019], "rmse": all_rmse,
            "zero_rmse": baseline, "correlations": correlations, "ablation": drop}


def make_land():
    rings = []
    with zipfile.ZipFile(ASSETS / "ne_50m_land.zip") as z:
        with shapefile.Reader(shp=io.BytesIO(z.read("ne_50m_land.shp"))) as reader:
            for shape in reader.iterShapes():
                west, south, east, north = shape.bbox
                if east < 118 or west > 180 or north < 18 or south > 57:
                    continue
                parts = [*shape.parts, len(shape.points)]
                polygon = []
                for first, last in zip(parts[:-1], parts[1:]):
                    points = shape.points[first:last]
                    if len(points) > 3:
                        polygon.append([[round(x, 4), round(y, 4)] for x, y in points])
                if polygon:
                    rings.append(polygon)
    (ASSETS / "land.json").write_text(json.dumps(rings, separators=(",", ":")), encoding="utf-8")


def records(frame):
    return json.loads(frame.reset_index().to_json(orient="records", date_format="iso", double_precision=9))


def main():
    RESULTS.mkdir(exist_ok=True)
    make_land()
    dates, lon, lat, ocean, fields = load_monthly()
    model, observed, fraction = (fields[k] for k in ("pisces_chla", "satellite_chla", "satellite_coverage"))
    matched = ocean & np.isfinite(model) & np.isfinite(observed) & (fraction >= .50)
    model_anomaly = climate_anomaly(model, matched, dates, REFERENCE)
    observed_anomaly = climate_anomaly(observed, matched, dates, REFERENCE)
    weights = area_weights(lon, lat)
    result = {"months": dates.strftime("%Y-%m").tolist(), "reference": list(REFERENCE),
              "driver_reference": list(DRIVER_REFERENCE), "regions": {}, "drivers": DRIVERS}
    all_monthly, all_annual, all_cycle = [], [], []
    for key, (label, bounds) in REGIONS.items():
        region = region_mask(key, lon, lat, ocean)
        keep = matched & region
        p, area = series(model, weights, keep)
        o, _ = series(observed, weights, keep)
        coverage = area / weights[region].sum()
        bias, _ = series(model - observed, weights, keep)
        square, _ = series((model - observed) ** 2, weights, keep)
        p_anomaly, _ = series(model_anomaly, weights, keep)
        o_anomaly, anomaly_area = series(observed_anomaly, weights, keep)
        p_full, _ = series(model, weights, np.broadcast_to(region, model.shape))
        monthly = pd.DataFrame(dict(pisces=p, satellite=o, pisces_full=p_full, rmse=np.sqrt(square),
                                    bias=bias, coverage=coverage, cells=keep.sum(axis=(1, 2)),
                                    anomaly_coverage=anomaly_area / weights[region].sum(),
                                    pisces_anomaly=p_anomaly, satellite_anomaly=o_anomaly), index=dates)
        monthly.index.name = "month"
        annual = annual_frame(monthly)
        subset = monthly.loc[REFERENCE[0]:REFERENCE[1]]
        cycle = subset[["pisces", "satellite", "coverage"]].where(subset.coverage >= .50)
        cycle = cycle.groupby(cycle.index.month).mean()
        cycle.index.name = "month"
        season = cycle.dropna(subset=["pisces", "satellite"])
        result["regions"][key] = {
            "name": label, "bounds": bounds, "cells": int(region.sum()),
            "monthly": records(monthly), "annual": records(annual), "cycle": records(cycle),
            "model_peak": int(season.pisces.idxmax()), "satellite_peak": int(season.satellite.idxmax()),
            "model_amplitude": float(season.pisces.max() - season.pisces.min()),
            "satellite_amplitude": float(season.satellite.max() - season.satellite.min()),
            "median_rmse": float(monthly.rmse.median()),
        }
        all_monthly.append(monthly.assign(region=key))
        all_annual.append(annual.assign(region=key))
        all_cycle.append(cycle.assign(region=key))
        if key == CASE_REGION:
            eligible = annual.loc[2002:2019, "satellite_anomaly"].dropna()
            case_years = {"high": int(eligible.idxmax()), "low": int(eligible.idxmin())}
            climatology_pair = keep & np.isfinite(observed_anomaly)
            drivers = {name: series(climate_anomaly(field, matched, dates, DRIVER_REFERENCE),
                                    weights, climatology_pair)[0]
                       for name, field in fields.items() if name in DRIVERS}
            driver_table = pd.DataFrame(drivers, index=dates)
            driver_table["satellite_anomaly"] = o_anomaly
            driver_table["pisces_anomaly"] = p_anomaly
            driver_table.index.name = "month"
            driver_table.to_csv(RESULTS / "环境变量距平.csv", encoding="utf-8-sig")
            result["cases"] = {}
            result["driver_diagnostics"] = driver_diagnostics(drivers, o_anomaly, dates)
            maps = {}
            for label, year in case_years.items():
                case = driver_table.loc[str(year)]
                peak_date = case.satellite_anomaly.idxmax() if label == "high" else case.satellite_anomaly.idxmin()
                prior = driver_table.loc[peak_date - pd.offsets.MonthBegin(1)]
                result["cases"][label] = {
                    "year": year, "anomaly": float(eligible[year]),
                    "model_anomaly": float(annual.loc[year, "pisces_anomaly"]),
                    "coverage": float(monthly.loc[str(year), "anomaly_coverage"].min()),
                    "peak_month": peak_date.strftime("%Y-%m"),
                    "peak": float(case.loc[peak_date, "satellite_anomaly"]),
                    "monthly": records(case),
                    "prior": {k: float(prior[k]) for k in DRIVERS},
                }
                maps[label] = np.stack(
                    [year_map(observed_anomaly, dates, year), year_map(model_anomaly, dates, year)]
                )
            np.savez_compressed(RESULTS / "case_maps.npz", **maps)
    for file, group in (("分区逐月评价.csv", all_monthly), ("分区年度距平.csv", all_annual),
                        ("分区季节循环.csv", all_cycle)):
        pd.concat(group).to_csv(RESULTS / file, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    squared = np.where(matched, (model - observed) ** 2, 0).sum(axis=0, dtype=np.float64)
    n = matched.sum(axis=0)
    rmse = np.sqrt(np.divide(squared, n, out=np.full(n.shape, np.nan), where=n > 0))
    np.savez_compressed(RESULTS / "evaluation_map.npz", rmse=rmse.astype("float32"), n=n.astype("int16"))
    (RESULTS / "atlas.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False,
                                                separators=(",", ":")), encoding="utf-8")
    print("Cases", [(k, v["year"], round(v["anomaly"], 4)) for k, v in result["cases"].items()], flush=True)


if __name__ == "__main__":
    main()
