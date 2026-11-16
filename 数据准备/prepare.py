"""Align verified downloads and produce coverage and matched chlorophyll diagnostics."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.font_manager import fontManager, FontProperties
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import xarray as xr

from download import END, PAR_NAME, RAW, ROOT


FIELDS = {
    "pisces": {"chl": "pisces_chla", "no3": "no3", "si": "si", "po4": "po4"},
    "satellite": {"CHL": "satellite_chla"},
    "glorys": {"thetao": "sst", "mlotst": "mld"},
    "sla": {"sla": "sla"},
    "par": {PAR_NAME: "par"},
}
START = {
    "pisces": "1993-01", "satellite": "1997-09", "glorys": "1993-01",
    "sla": "1993-01", "par": "1993-01",
}


def open_fields(path):
    ds = xr.open_dataset(path, engine="h5netcdf")
    mapping = {old: new for old, new in (("lat", "latitude"), ("lon", "longitude"))
               if old in ds.dims}
    ds = ds.rename(mapping)
    if "depth" in ds.dims:
        if ds.sizes["depth"] != 1:
            raise ValueError(f"multiple depths in {path.name}")
        ds = ds.isel(depth=0, drop=True)
    timestamps = pd.DatetimeIndex(ds.time.values).to_period("M").to_timestamp()
    return ds.assign_coords(time=timestamps).sortby("latitude").sortby("longitude")


def edges(centers, low, high):
    centers = np.asarray(centers, dtype=np.float64)
    if len(centers) < 2 or np.any(np.diff(centers) <= 0):
        raise ValueError("grid coordinates must be strictly increasing")
    middle = (centers[:-1] + centers[1:]) / 2
    return np.clip(np.r_[2 * centers[0] - middle[0], middle,
                         2 * centers[-1] - middle[-1]], low, high)


def overlap(dest, source):
    lengths = np.maximum(0, np.minimum(dest[1:, None], source[None, 1:])
                          - np.maximum(dest[:-1, None], source[None, :-1]))
    return csr_matrix(lengths)


def latitude_edges(points):
    return np.sin(np.deg2rad(edges(points, 20, 55)))


def longitude_edges(points):
    return np.deg2rad(edges(points, 120, 180))


def area_weights(dest_lat, dest_lon):
    return np.outer(np.diff(latitude_edges(dest_lat)), np.diff(longitude_edges(dest_lon)))


def aggregate(source, lat, lon):
    """Conservative spherical area overlap for clean rectilinear source cells."""
    values = source.transpose("time", "latitude", "longitude").to_numpy()
    y = overlap(latitude_edges(lat), latitude_edges(source.latitude.to_numpy()))
    x = overlap(longitude_edges(lon), longitude_edges(source.longitude.to_numpy()))
    full_area = area_weights(lat, lon)
    average = np.full((values.shape[0], len(lat), len(lon)), np.nan, dtype=np.float32)
    coverage = np.zeros_like(average)
    for i, field in enumerate(values):
        valid = np.isfinite(field)
        if source.name in {"chl", "CHL"}:
            valid &= field > 0
        raw = (x @ (y @ np.where(valid, field, 0)).T).T
        area = (x @ (y @ valid.astype(np.float64)).T).T
        np.divide(raw, area, out=average[i], where=area > 0)
        coverage[i] = np.clip(area / full_area, 0, 1)
    coords = {"time": source.time.values, "latitude": lat, "longitude": lon}
    return (xr.DataArray(average, coords=coords, dims=tuple(coords), attrs=source.attrs),
            xr.DataArray(coverage, coords=coords, dims=tuple(coords)))


def read_product(product, through, lat=None, lon=None):
    files = sorted(path for path in (RAW / product).glob("*.nc") if ".partial." not in path.name)
    first = pd.Period(START[product], freq="M")
    pieces = []
    for path in files:
        with open_fields(path) as ds:
            ds = ds.sel(time=slice(None, through.end_time))
            if ds.sizes["time"] == 0:
                continue
            fields = {}
            for old, new in FIELDS[product].items():
                var = ds[old]
                if product == "pisces":
                    fields[new] = var.transpose("time", "latitude", "longitude").load()
                else:
                    fields[new], fraction = aggregate(var, lat, lon)
                    if product == "satellite":
                        fields["satellite_coverage"] = fraction
            pieces.append(xr.Dataset(fields))
    if not pieces:
        raise ValueError(f"{product}: no source data")
    data = xr.concat(pieces, dim="time", join="exact").sortby("time")
    months = pd.DatetimeIndex(data.time.values).to_period("M")
    expected = pd.period_range(first, through, freq="M")
    if not months.equals(expected):
        raise ValueError(f"{product}: missing {expected.difference(months).tolist()} or repeated months")
    print(f"{product}: {len(months)} months, {months[0]} through {months[-1]}", flush=True)
    return data


def metrics(dataset):
    area = xr.DataArray(area_weights(dataset.latitude.values, dataset.longitude.values),
                        coords=dataset.ocean.coords, dims=dataset.ocean.dims)
    model = dataset.pisces_chla
    satellite = dataset.satellite_chla
    model_area = area.where(dataset.ocean & np.isfinite(model)).sum(("latitude", "longitude"))
    valid = dataset.ocean & np.isfinite(model) & np.isfinite(satellite)
    dims = ("latitude", "longitude")
    satellite_month = dataset.satellite_coverage.notnull().any(dims)
    table = {}
    for label, mask in (("any", valid), ("at_least_half", valid & (dataset.satellite_coverage >= 0.5))):
        weights = area.where(mask)
        paired_area = weights.sum(dims)
        observed_area = (weights * dataset.satellite_coverage).sum(dims)
        paired_area = paired_area.where(paired_area > 0)
        error = (model - satellite).where(mask)
        table[f"{label}_n_cells"] = mask.sum(dims)
        table[f"{label}_paired_grid_fraction"] = paired_area / model_area
        table[f"{label}_observed_area_fraction"] = (observed_area / model_area).where(satellite_month)
        table[f"{label}_pisces"] = (model * weights).sum(dims) / paired_area
        table[f"{label}_satellite"] = (satellite * weights).sum(dims) / paired_area
        table[f"{label}_bias"] = (error * weights).sum(dims) / paired_area
        table[f"{label}_mae"] = (abs(error) * weights).sum(dims) / paired_area
        table[f"{label}_rmse"] = np.sqrt(((error ** 2 * weights).sum(dims)) / paired_area)
    table["pisces_unpaired_region_mean"] = (model * area.where(dataset.ocean)).sum(
        ("latitude", "longitude")) / model_area
    for name in ("no3", "si", "po4", "sst", "sst_anomaly", "mld", "sla", "par"):
        if name in dataset:
            table[f"{name}_valid_area_fraction"] = area.where(
                dataset.ocean & np.isfinite(dataset[name])).sum(
                ("latitude", "longitude")) / area.where(dataset.ocean).sum()
    return xr.Dataset(table).to_dataframe().rename_axis("month")


def write_figures(dataset, table, out, example):
    fontfile = Path("C:/Windows/Fonts/msyh.ttc")
    if fontfile.exists():
        fontManager.addfont(fontfile)
        plt.rcParams["font.family"] = FontProperties(fname=fontfile).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axis = plt.subplots(figsize=(10, 3.3), constrained_layout=True)
    observed = table["any_observed_area_fraction"]
    axis.plot(table.index, 100 * observed, color="#236A87")
    start, first_observation = table.index[0], observed.first_valid_index()
    if first_observation is not None and first_observation > start:
        axis.axvspan(start, first_observation, color="#ECEFF1")
        axis.text(start + (first_observation - start) / 2, 50, "卫星记录开始前",
                  color="#4B545A", ha="center", va="center")
    axis.set(title="西北太平洋叶绿素逐月卫星有效覆盖",
             ylabel="占 PISCES 海域面积 (%)", xlabel="月份", ylim=(0, 105))
    axis.set_xlim(table.index[0], table.index[-1])
    axis.grid(axis="y", alpha=0.22)
    fig.savefig(out / "逐月有效覆盖.png", dpi=175)
    plt.close(fig)

    frame = dataset.sel(time=pd.Timestamp(example))
    extent = {"shading": "auto", "rasterized": True}
    shape = (frame.longitude, frame.latitude)
    fields = [frame.pisces_chla, frame.satellite_chla,
              frame.pisces_chla - frame.satellite_chla]
    positive = np.r_[fields[0].values.ravel(), fields[1].values.ravel()]
    positive = positive[np.isfinite(positive) & (positive > 0)]
    vmin, vmax = np.quantile(positive, [0.02, 0.98])
    norm = LogNorm(vmin=vmin, vmax=vmax)
    lim = float(np.nanquantile(abs(fields[2]), 0.98))
    panels = [("PISCES 回报", "viridis", norm), ("卫星观测", "viridis", norm),
              ("回报减观测", "RdBu_r", TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True, sharey=True)
    artists = []
    for axis, da, (title, cmap, limits) in zip(axes, fields, panels):
        land = np.where(frame.ocean, np.nan, 1)
        axis.pcolormesh(*shape, land, cmap="Greys", vmin=0, vmax=2.7, **extent)
        artists.append(axis.pcolormesh(*shape, da.where(frame.ocean), cmap=cmap, norm=limits, **extent))
        axis.set(xlim=(120, 180), ylim=(20, 55), title=title, xlabel="经度 (°E)")
        axis.set_xticks([120, 140, 160, 180])
    axes[0].set_ylabel("纬度 (°N)")
    fig.suptitle(f"{example} 西北太平洋表层叶绿素")
    fig.colorbar(artists[0], ax=axes[:2], label="mg/m³", shrink=0.82)
    fig.colorbar(artists[2], ax=axes[2], label="mg/m³", shrink=0.82)
    fig.savefig(out / f"{example}_叶绿素对比.png", dpi=175)
    plt.close(fig)


def audit_cell(dataset, example, out):
    """Verify a sampled output cell against the native files without sparse remapping."""
    month = pd.Timestamp(example)
    lat, lon = 34.5, 144.5
    result = {"month": example, "latitude": lat, "longitude": lon}
    aligned = dataset.sel(time=month, latitude=lat, longitude=lon)
    for name, var in (("pisces", "chl"), ("satellite", "CHL")):
        for path in sorted((RAW / name).glob("*.nc")):
            if ".partial." in path.name:
                continue
            with open_fields(path) as native:
                if month not in native.get_index("time"):
                    continue
                sample = native[var].sel(time=month)
                result[f"{name}_file"] = path.relative_to(ROOT).as_posix()
                if name == "pisces":
                    result["pisces_mg_m3"] = float(sample.sel(latitude=lat, longitude=lon))
                    break
                y_edges, x_edges = latitude_edges(sample.latitude.values), longitude_edges(sample.longitude.values)
                y0, y1 = np.sin(np.deg2rad([lat - 0.125, lat + 0.125]))
                x0, x1 = np.deg2rad([lon - 0.125, lon + 0.125])
                y = np.maximum(0, np.minimum(y_edges[1:], y1) - np.maximum(y_edges[:-1], y0))
                x = np.maximum(0, np.minimum(x_edges[1:], x1) - np.maximum(x_edges[:-1], x0))
                data = sample.isel(latitude=np.flatnonzero(y), longitude=np.flatnonzero(x)).to_numpy()
                weight = np.outer(y[y > 0], x[x > 0])
                valid = np.isfinite(data) & (data > 0)
                result["satellite_valid_pixels"] = int(valid.sum())
                result["satellite_mg_m3"] = float(np.average(data[valid], weights=weight[valid]))
                result["satellite_cell_fraction"] = float(
                    np.clip(weight[valid].sum() / ((y1 - y0) * (x1 - x0)), 0, 1)
                )
                break
    for field, value in (("pisces_chla", "pisces_mg_m3"), ("satellite_chla", "satellite_mg_m3"),
                         ("satellite_coverage", "satellite_cell_fraction")):
        if not np.isclose(float(aligned[field]), result[value], rtol=1e-6, atol=1e-8):
            raise ValueError(f"audit mismatch in {field}")
    result["bias_mg_m3"] = result["pisces_mg_m3"] - result["satellite_mg_m3"]
    (out / "格点回查.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", default=str(END))
    parser.add_argument("--chlorophyll-only", action="store_true")
    args = parser.parse_args()
    through = pd.Period(args.through, freq="M")
    out = ROOT / ("验证产物" if through == END and not args.chlorophyll_only else f"配对检查_{through}")
    out.mkdir(parents=True, exist_ok=True)
    data = read_product("pisces", through)
    lat, lon = data.latitude.values, data.longitude.values
    satellite = read_product("satellite", through, lat, lon)
    dataset = xr.merge([data, satellite], join="outer")
    dataset["ocean"] = np.isfinite(dataset.pisces_chla).any("time")
    if not args.chlorophyll_only:
        for product in ("glorys", "sla", "par"):
            aligned = read_product(product, through, lat, lon)
            dataset = xr.merge([dataset, aligned], join="exact")
        for name in ("sst", "mld", "sla", "par"):
            dataset[name] = dataset[name].where(dataset.ocean)
        if through >= pd.Period("2014-12", freq="M"):
            reference = dataset.sst.sel(time=slice("1998-01", "2014-12")).groupby("time.month").mean()
            dataset["sst_anomaly"] = (dataset.sst.groupby("time.month") - reference).drop_vars("month")
            dataset["sst_anomaly"].attrs.update(units=dataset.sst.attrs.get("units", "degrees_C"),
                                                reference_period="1998-01 to 2014-12")
        dataset.par.attrs["source_transition"] = "SRB through 2000-12; CERES SYN1deg since 2001-01"
    dataset["satellite_coverage"].attrs.update(
        units="1", description="Fraction of the full target cell covered by valid satellite Chl-a")
    dataset.attrs.update(region="Northwest Pacific bounding box, 120–180 E, 20–55 N",
                         land_mask="Cells with no finite surface PISCES chlorophyll in the time window",
                         remap="Spherical rectilinear overlap; field means normalized by valid source area")
    partial = out / "西北太平洋月网格.partial.nc"
    encoding = {name: {"zlib": True, "complevel": 3, "dtype": "float32",
                       "chunksizes": (1, len(lat), len(lon))}
                for name, field in dataset.data_vars.items()
                if field.dims == ("time", "latitude", "longitude")}
    dataset.to_netcdf(partial, engine="h5netcdf", encoding=encoding)
    partial.replace(out / "西北太平洋月网格.nc")
    summary = metrics(dataset)
    summary.to_csv(out / "逐月覆盖与基线误差.csv", encoding="utf-8-sig", na_rep="")
    preview = str(min(pd.Period("1998-04", freq="M"), through))
    write_figures(dataset, summary, out, preview)
    audit_cell(dataset, preview, out)


if __name__ == "__main__":
    main()
