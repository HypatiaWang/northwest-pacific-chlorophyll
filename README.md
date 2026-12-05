# 西北太平洋表层叶绿素

这个项目用卫星数据和海洋模型研究西北太平洋表层叶绿素的季节变化。叶绿素可以帮助我们估计浮游植物大致有多少。项目比较不同海区和年份，也用生态模型探索光照、营养盐和摄食等过程的影响。

## 启动演示

1. 在仓库根目录用 Python 3.12 建立环境。以下示例适用于 Windows PowerShell。

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. 从 [GitHub 数据发布页](https://github.com/HypatiaWang/northwest-pacific-chlorophyll/releases/tag/data-v1) 下载 `northwest-pacific-monthly-grid.nc`，改名为 `西北太平洋月网格.nc`，放入 `数据准备/验证产物/`。访问发布页需有仓库权限。数据来源、校验值和重建步骤见 [数据说明](数据准备/数据说明.md)。
3. 如果 `数据准备/验证产物/model_monthly.nc` 还没生成，先生成图集月数据，再启动服务。

   ```powershell
   .\.venv\Scripts\python.exe '服务/图集/build_model_atlas.py'
   .\.venv\Scripts\python.exe '服务/start_services.py'
   ```

   已有 `model_monthly.nc` 时，直接运行最后一条命令。macOS 和 Linux 将 Python 路径换为 `.venv/bin/python`。

| 浏览器入口 | 能看什么 |
| --- | --- |
| [交付版图集](http://127.0.0.1:8766/) | 按月份浏览海域地图，比较卫星观测，查看季节曲线和历史异常年份。 |
| [站点预测](http://127.0.0.1:8788/) | 选站点看典型的 12 个月曲线、历史变化范围和 NEMURO 条件模拟。 |

全区图集采用 2002–2019 年的卫星同月平均值。2026–2035 年显示重复的典型季节变化。2020–2025 年的八站测试中，历史同月平均值的误差更低，NEMURO 用于探索变化过程和检验不同情景。详见 [模型效果与局限](文档/口径与性能说明.md)。

## LLM 调参实验

Codex 根据模拟偏差和生态过程提出参数修改，再用 NEMURO 重跑并评分。四个独立格点上，锁定的 LLM 候选四点平均 RMSE 为 0.6268 mg/m³，贝叶斯 N1 为 0.6440 mg/m³。

- [调参记录、独立验证与三张汇报图表](实验/LLM调参/README.md)
- [LLM 候选参数版全域演示图集](服务/LLM图集/README.md)

## 代码与成果

| 目录 | 内容 |
| --- | --- |
| [数据准备](数据准备/) | 下载、对齐和核对月数据的脚本。大型 `.nc` 文件保存在本机。 |
| [实验](实验/) | [PISCES 校准](实验/PISCES/运行说明.md)、[NEMURO 实验](实验/NEMURO/首轮实验记录.md)及评分结果。旧 PISCES 图集保存在 [历史图集](实验/PISCES/历史图集/分析与验收.md) 中供对照。 |
| [服务](服务/) | 交付版图集、站点预测和统一启动脚本。接口和联调步骤见 [接口说明](文档/接口说明.md)。 |
| [文档](文档/) | [课程实验方案](文档/课程实验方案.md)、[PISCES 实验报告](文档/西北太平洋叶绿素回报校准实验报告.docx)、[NEMURO 实验报告](文档/西北太平洋叶绿素生态模型优化实验报告.docx)和[智能体辅助实验报告](文档/智能体辅助NEMURO叶绿素模拟改进实验报告.docx)。 |

## 数据署名

Generated using E.U. Copernicus Marine Service Information. [PISCES](https://doi.org/10.48670/moi-00019)、[GlobColour](https://doi.org/10.48670/moi-00281)、[GLORYS12V1](https://doi.org/10.48670/moi-00021)、[DUACS SLA](https://doi.org/10.48670/moi-00148)。地表 PAR 来自 [NASA POWER](https://power.larc.nasa.gov/docs/faqs/data/)。
