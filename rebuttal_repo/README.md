# ComInf 补充实验

本目录收录 ComInf 的实验代码、配置、逐图指标和统计汇总。读者可直接从 CSV 复核结果。完整训练另需模型代码、输入数据及中间预测。

## 快速核验

在本目录执行以下命令，仅使用 Python 3 标准库，不启动训练或写入结果。

```bash
python3 verify_tables.py
```

脚本核对 [194 组训练记录](tables/ComInf_5000_manifest.csv)的分组、路径唯一性、实际步数和选模步数，再用逐图记录复算六组汇总的均值与样本标准差。清单中的 `result` 是原实验环境的相对路径。原始预测与检查点未随附，脚本不检验权重或重算模型预测。

## 结果索引

| 实验 | 数据 |
|---|---|
| 固定图社区标签与图 4 | [标签对照](tables/R1_label_long_summary.csv) · [ComInf 与 TWIND 配对](tables/R1_twind_5000_summary.csv) |
| 社区内外传播偏好 | [逐图结果](tables/R3_1218_5000_ratios.csv) · [四种比例汇总](tables/R3_1218_5000_ratios_summary.csv) |
| 阈值及社区标签贡献 | [全局与双阈值、同标签基线差值](tables/R3_1218_5000_q1_summary.csv) · [标签扰动](tables/R3_1218_5000_noise.csv) |
| 种子识别与阶段二对照 | [逐图结果](tables/R3_1218_5000_seeds.csv) · [配对差与区间](tables/R3_1218_5000_seeds_summary.csv) |
| 传播概率及跨社区恢复 | [概率误差](tables/R3_1218_5000_edges_summary.csv) · [分组召回率](tables/R3_1218_5000_recall_summary.csv) |
| 方向与基线比较 | [Mastodon 模拟](tables/R3_1218_mast_summary.csv) · [同分布对照](tables/R3_1218_equal_summary.csv) · [LIPN 独立变体](tables/R3_LIPN_variant_medium1000_summary.csv) |
| 可扩展性 | [三档同预算计时](tables/R3_scale_50_100.csv) · [1,000 节点长程计时](dec18/runs/scale_1000/result.json) |

### 如何读表

- 固定图模型的统一上限为 5,000 步，两阶段模型为 500/5,000 步。预算调整前已查看 10,000 步结果。[图 4 旧预算](tables/R1_fig4_long_summary.csv)与[种子对照旧预算](tables/R3_1218_seeds_summary.csv)用于敏感性分析。
- `m` 表示每图级联数，`ratio` 表示社区内外平均传播概率之比，`ap` 表示平均精度。种子表中 `delta` 为完整后验减随机激活节点的 AP。不同表的差值定义见[评分代码](dec18/check5000.py)。
- 同分布对照表的 ComInf 为早期短程设置。查 5,000 步结果时使用四种比例汇总的 `ratio=1`。Mastodon 是在观测拓扑上的模拟，方向得分只针对已知单向联系。LIPN 使用独立变体，作者版退火规则未核实。
- 跨规模耗时比较使用 50/100 步、8 个 CPU 线程。共享主机上的其他任务会影响计时。

## 代码与依赖

| 目录 | 用途 |
|---|---|
| `budget5000/`、`label_long/`、`dec18/` | 统一预算训练、方向实验、概率误差、规模测试与评分 |
| `r1_extra/`、`fig4_long/` | 固定拓扑模拟、基线和图 4 配对实验 |
| `section3/`、`section4/`、`section5/` | LFR 配对、真实拓扑模拟、敏感性与规模分析 |
| `e1/`、`e23/`、`e4/`、`e5/` | 预算、基线、数据覆盖核查及 LIPN 独立变体 |
| `configs/`、`scripts/`、`tests/` | 配置、通用计算、C++ 扩展源码和测试 |

完整实验在 Linux 上使用 Python、NumPy、NetworkX、PyTorch、tqdm、Matplotlib 和 g++。原目录与 `DNIT/` 并列，部分脚本从 `../DNIT/mycode/`、`../DNIT/baseline/`、`../DNIT/dataset/` 和 `../DNIT/result/` 读取代码或数据。若迁移到不同层级，需要调整这些路径。运行依赖 `runs/`、`logs/`、编译产物或历史存档的脚本前，应准备对应目录和输入。训练及评分脚本可能写入同名结果文件。
