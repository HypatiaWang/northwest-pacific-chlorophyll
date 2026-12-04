"""从共享月格网重建交付版图集使用的 model_monthly.nc。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr

DATA = Path(__file__).resolve().parents[2] / "数据准备" / "验证产物"
SOURCE = DATA / "西北太平洋月网格.nc"
OUTPUT = DATA / "model_monthly.nc"
REFERENCE = ("2002", "2019")
HISTORY = pd.date_range("1993-01", "2025-12", freq="MS")
MONTHS = pd.date_range(HISTORY[0], "2035-12", freq="MS")
MODEL_FIELD = "pisces_chla"  # 保留图集接口的字段名


def build_data_layer(source: Path, output: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"缺少共享月格网：{source}")
    with xr.open_dataset(source, engine="h5netcdf") as ds:
        if not pd.DatetimeIndex(ds.time.values).equals(HISTORY):
            raise ValueError("共享月格网应完整覆盖 1993 年 1 月至 2025 年 12 月。")
        lat = ds.latitude.to_numpy()
        lon = ds.longitude.to_numpy()
        ocean = ds.ocean.to_numpy().astype(bool)
        if ocean.shape != (141, 241):
            raise ValueError("共享月格网应包含 141 个纬度和 241 个经度。")

        history = ds.satellite_chla.sel(time=slice(*REFERENCE))
        climatology = history.groupby("time.month").mean("time").to_numpy()
        month_index = MONTHS.month.to_numpy() - 1
        model = np.ascontiguousarray(climatology[month_index], dtype=np.float32)
        observed = np.full((len(MONTHS), *ocean.shape), np.nan, dtype=np.float32)
        coverage = np.full_like(observed, np.nan)
        observed[:len(HISTORY)] = ds.satellite_chla.to_numpy()
        coverage[:len(HISTORY)] = ds.satellite_coverage.to_numpy()

    grid = ("time", "latitude", "longitude")
    dataset = xr.Dataset(
        {
            MODEL_FIELD: (grid, model),
            "satellite_chla": (grid, observed),
            "satellite_coverage": (grid, coverage),
            "ocean": (("latitude", "longitude"), ocean),
        },
        coords={"time": MONTHS, "latitude": lat, "longitude": lon},
    )
    dataset[MODEL_FIELD].attrs.update(
        long_name="我方季节预测模型叶绿素（观测逐月气候态，参考期 2002-2019）",
        units="mg m-3",
    )
    dataset.attrs.update(
        title="西北太平洋我方模型叶绿素月网格（含 2026-2035 预测段）",
        source_model="nemuro-optimization-lab / forecast_console 季节预测算法",
    )
    encoding = {name: {"zlib": True, "complevel": 4} for name in dataset.data_vars}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / output.name
        dataset.to_netcdf(temporary, engine="h5netcdf", encoding=encoding)
        temporary.replace(output)


if __name__ == "__main__":
    build_data_layer(SOURCE, OUTPUT)
    print(f"已生成 {len(MONTHS)} 个月的图集数据：{OUTPUT}")
