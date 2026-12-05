"""Load one frozen parameter configuration shared by the validation and atlas."""
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
EXPERIMENT = REPO / "实验" / "LLM调参"
PARAMS = EXPERIMENT / "参数锁定.json"
LEGACY_ATLAS = REPO / "实验" / "PISCES" / "历史图集"
CODE = "LLM-R2"
NAME = "NEMURO LLM 候选（第二轮）"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def solver_fingerprint():
    solver = REPO / "实验" / "NEMURO" / "nemuro_box.py"
    # Match the line endings used by the original run on Windows.
    source = solver.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(source).hexdigest()


@lru_cache(maxsize=1)
def lock():
    return json.loads(PARAMS.read_text(encoding="utf-8"))


def parameters(code=CODE):
    entry = lock()["models"][code]["parameters"]
    eco = tuple(float(entry[k]) for k in
                ("vmax_small", "k_no3_small", "k_no3_large", "grazing_small"))
    return float(entry["vmax_large"]), eco


@lru_cache(maxsize=1)
def core():
    os.environ["NEMURO_REPO"] = str(REPO)
    os.environ["NEMURO_LAB"] = str(REPO / "实验" / "NEMURO" / "评估")
    sys.path.insert(0, str(REPO / "数据准备" / ".deps"))
    spec = importlib.util.spec_from_file_location(
        "demo_forecast_core", REPO / "服务" / "站点预测" / "service.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not module.MODEL_IMPORT_OK:
        raise RuntimeError(module.MODEL_IMPORT_ERROR)
    return module
