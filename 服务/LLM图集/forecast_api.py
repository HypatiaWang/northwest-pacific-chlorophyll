"""Same-origin station endpoints for the locked LLM candidate atlas."""
import math
import threading

import numpy as np
import xarray as xr

from candidate import CODE, NAME, PARAMS, ROOT, core, sha256

PARAMETER_SHA256 = sha256(PARAMS)
_MODEL_LOCK = threading.Lock()


def config():
    result = core().config()
    result.update(default_model=CODE, model_label=NAME, parameter_lock_sha256=PARAMETER_SHA256)
    return result


def forecast(params):
    """Validate all inputs before entering the delivered numerical model."""
    def value(name, default):
        return params.get(name, [str(default)])[0]

    try:
        lon, lat = float(value("lon", 144.5)), float(value("lat", 34.5))
        year = int(value("year", 2026))
        anomaly = float(value("anomaly", 0))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("经纬度、年份或情景距平格式不正确") from None
    if not all(math.isfinite(v) for v in (lon, lat, anomaly)):
        raise ValueError("经纬度和情景距平必须是有限数值")
    if not (120 <= lon <= 180 and 20 <= lat <= 55):
        raise ValueError("经纬度须在120–180°E、20–55°N内")
    if any(abs(v * 4 - round(v * 4)) > 1e-6 for v in (lon, lat)):
        raise ValueError("经纬度须位于0.25°网格上")
    if not 2020 <= year <= 2035:
        raise ValueError("目标年份须在2020–2035之间")
    if not -.5 <= anomaly <= .5:
        raise ValueError("情景距平须在±0.5 mg/m³内")
    mode = value("model_mode", CODE)
    if mode not in ("N0", CODE):
        raise ValueError("机制模型版本须为 N0 或 LLM-R2")
    include = value("include_model", "1") not in ("0", "false", "False")
    # Serialize JIT/integration: concurrent cold requests must not compile the
    # same solver or consume an unbounded number of CPU workers.
    with _MODEL_LOCK:
        svc = core()
        result = svc.forecast(lon, lat, year, anomaly=anomaly,
                              include_model=False, model_mode=mode)
        result["summary"] = {"model_mean": None}
        result["parameter_lock_sha256"] = PARAMETER_SHA256
        if not result.get("ok") or not include:
            return result
        model = None
        if mode == CODE:
            path = ROOT / "data" / "nemuro_monthly.nc"
            with xr.open_dataset(path, engine="h5netcdf") as ds:
                if ds.attrs.get("parameter_lock_sha256") != PARAMETER_SHA256:
                    raise ValueError("月场版本与当前锁定参数不一致。")
                values = ds.nemuro_forecast.sel(longitude=lon, latitude=lat, time=str(year)).values
                if len(values) == 12 and np.isfinite(values).all():
                    model = values.astype(float).tolist()
        else:
            model = svc.model_forecast(lon, lat, year, mode)
        result["model_available"] = model is not None
        result["summary"]["model_mean"] = float(np.mean(model)) if model is not None else None
        for i, month in enumerate(result["months"]):
            month["model"] = None if model is None else model[i]
        result["model_metrics"] = (svc._metric(model, [m["obs"] for m in result["months"]])
                                   if model is not None and result["is_backtest"] else None)
        result["model_method"] = "LLM 候选参数，气候态驱动逐格点条件模拟" if mode == CODE else "N0 默认参数，气候态驱动条件模拟"
        if model is None:
            result["model_warning"] = "该格点未通过完整驱动、自旋起或数值检查，机制模拟无有效结果。"
        return result
