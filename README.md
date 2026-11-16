# 西北太平洋表层叶绿素模拟与回报评估

本项目在 120°E–180°、20°N–55°N 的月格网上比较 PISCES 回报与卫星叶绿素，开展 PISCES 回报校准、NEMURO 机制调参和分区可视化。

## 安装环境

在仓库根目录使用 Python 3.12 创建虚拟环境。先用 `python --version` 确认当前终端使用的是 3.12。以下命令适用于 Windows PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS 和 Linux 可用 `python3.12 -m venv .venv`，并用 `.venv/bin/python` 替换下列命令里的 Python 路径。

## 准备共享数据

1. 登录已接受仓库邀请的 GitHub 账号，打开[统一月格网 Release](https://github.com/HypatiaWang/northwest-pacific-chlorophyll/releases/tag/data-v1)，下载 `northwest-pacific-monthly-grid.nc`。
2. 将文件改名为 `西北太平洋月网格.nc`，放到 `数据准备/验证产物/`。该文件约 350 MiB，覆盖 1993 年 1 月至 2025 年 12 月。
3. 可用 `Get-FileHash -Algorithm SHA256 '数据准备/验证产物/西北太平洋月网格.nc'` 核对文件。SHA-256 应为 `54ce91f91fb72fedc0fcb05f819f64d49a3d54a7720f285458ce8f4833cd9481`，与两条实验路线登记的数据指纹一致。

数据源、处理方法和从原始数据重建格网的程序见[数据说明](数据准备/数据说明.md)。

## 运行实验

在仓库根目录按所需路线执行命令。复跑会更新各实验目录下的结果。

| 任务 | PowerShell 命令 | 说明 |
| --- | --- | --- |
| PISCES 校准 | `.\.venv\Scripts\python.exe 'PISCES课程实验/run_experiment.py'` | [复跑说明](PISCES课程实验/运行说明.md) |
| PISCES 图件 | `.\.venv\Scripts\python.exe 'PISCES课程实验/plot_results.py'` | 使用校准脚本生成的留出期 NetCDF |
| NEMURO 首轮 | `.\.venv\Scripts\python.exe 'NEMURO独立首轮/run_first_trial.py'` | [首轮实验记录](NEMURO独立首轮/首轮实验记录.md)和[后续调参步骤](NEMURO独立首轮/过程对照与自动调参记录.md) |
| 西北太平洋图集 | `.\.venv\Scripts\python.exe '西北太平洋图集/server.py'` | 启动后打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/) |

## 数据署名

Generated using E.U. Copernicus Marine Service Information. [PISCES](https://doi.org/10.48670/moi-00019)、[GlobColour](https://doi.org/10.48670/moi-00281)、[GLORYS12V1](https://doi.org/10.48670/moi-00021)、[DUACS SLA](https://doi.org/10.48670/moi-00148)。地表 PAR 来自 [NASA POWER](https://power.larc.nasa.gov/docs/faqs/data/)。
