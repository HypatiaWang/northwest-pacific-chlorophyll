"""启动交付版图集和站点预测服务。"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SERVICES = Path(__file__).resolve().parent
DATA = SERVICES.parent / "数据准备" / "验证产物"


def listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.4):
            return True
    except OSError:
        return False


def wait_http(url: str, process: subprocess.Popen | None, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"进程已退出（{process.returncode}）：{url}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"服务未就绪：{url}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--forecast-port", type=int, default=8788)
    parser.add_argument("--atlas-port", type=int, default=8766)
    parser.add_argument("--no-warmup", action="store_true", help="跳过站点预测预热")
    parser.add_argument("--skip-forecast", action="store_true")
    parser.add_argument("--skip-atlas", action="store_true")
    args = parser.parse_args()

    tasks = []
    if not args.skip_atlas:
        tasks.append(("交付版图集", "图集/server.py", args.atlas_port, "/api/meta",
                      DATA / "model_monthly.nc", [], 60))
    if not args.skip_forecast:
        warmup = ["--no-warmup"] if args.no_warmup else []
        tasks.append(("站点预测", "站点预测/app.py", args.forecast_port, "/api/health",
                      DATA / "西北太平洋月网格.nc", warmup, 120))

    probe_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    children = []
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        for label, script, port, endpoint, data, extra, timeout in tasks:
            url = f"http://{probe_host}:{port}"
            process = None
            if not listening(probe_host, port):
                if not data.is_file():
                    raise RuntimeError(f"{label}缺少数据文件：{data}")
                entry = SERVICES / script
                command = [sys.executable, str(entry), "--host", args.host, "--port", str(port), *extra]
                process = subprocess.Popen(command, cwd=entry.parent, env=env)
                children.append(process)
            wait_http(url + endpoint, process, timeout if process else 2)
            print(f"{label}  {url}/", flush=True)

        if children:
            print("按 Ctrl+C 停止本次启动的服务。", flush=True)
            while all(child.poll() is None for child in children):
                time.sleep(0.5)
            raise RuntimeError("服务进程已退出，请查看终端日志。")
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
