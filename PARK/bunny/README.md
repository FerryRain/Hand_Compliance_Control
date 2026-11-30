# 用 PARK 探索 Stanford Bunny

这个实验比较 PARK 在同一只兔子上的两次探索。两次都从相同的四指接触姿态出发，种子为 `20261127`，以 100 Hz 独立运行 600 仿真秒。240 秒是各自轨迹的中途检查点。兔子按比例放大 2.312 倍，最长边为 36.0 cm，与正式实验中的梨相同。[冻结的几何和初态](https://huggingface.co/datasets/FerryZh/full-hand-active/resolve/main/park/supplemental/stanford-bunny/fixtures.zip) · [斯坦福扫描模型署名](../../Module/assets/ATTRIBUTION.md)

原控制器以历史接触腕姿求解复触。在兔子微调中，历史腕姿与实测腕姿的夹角超过原有的 1.12 rad 时，求解器改用当前实测腕姿。两次共用六个候选位置、指尖支撑、间隙与载荷门槛，以及同一重建器。五物体主实验使用原控制器。[实际采集所用的复触代码](ear-recovery/measured-wrist/measured_recovery.py) · [默认 PARK 方法](../README.md)

## 看结果

| 条件 | 仿真秒 | 覆盖率 C25 | 重建 F@5 mm | 平均表面误差 | 两耳上段 5 mm 召回率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 两次运行 | 240 | 54.89% | 61.26% | 11.78 mm | 36.59% |
| 原设置 | 600 | 55.83% | 62.50% | 10.94 mm | 39.87% |
| 复触微调 | 600 | 89.34% | 82.65% | 3.22 mm | 63.91% |

同步视频左侧是原设置，右侧是微调。约第 18 秒对应仿真 247.45 秒，右侧首次下发调整后的复触目标。原轨迹最后一次有效接触在 286.48 秒，微调后一直采到 600 秒。耳部召回率统计模型高度最高 20% 内、距离重建表面不超过 5 mm 的参考采样点比例。[同步视频](https://huggingface.co/datasets/FerryZh/full-hand-active/resolve/main/park/supplemental/stanford-bunny/exploration-comparison.mp4) · [重建对照图](https://huggingface.co/datasets/FerryZh/full-hand-active/blob/main/park/supplemental/stanford-bunny/comparison.png) · [完整 CSV](https://huggingface.co/datasets/FerryZh/full-hand-active/blob/main/park/supplemental/stanford-bunny/comparison.csv)

## 核验下载的记录

在 GitHub `main` 检出根目录运行。第一条命令从 Hugging Face 的固定数据修订下载三个 ZIP，校验后展开到 `PARK/bunny/fixtures/` 和 `PARK/bunny/recorded/`。第二条命令可随时离线核验两场轨迹、冻结模型与初态、评分、复触源码和视频。这两步只需要 Python 标准库。[Hugging Face 文件目录](https://huggingface.co/datasets/FerryZh/full-hand-active/tree/main/park/supplemental/stanford-bunny) · [逐文件清单](manifest.json)

```bash
python -m PARK.bunny prepare
python -m PARK.bunny verify
```

## 从相同初态重新采集

如果已经手动下载三个 ZIP，可用 `python -m PARK.bunny prepare --data 下载目录` 展开。重新采集还需要共享模型和运行资产。在安装 Hugging Face CLI 的环境中运行下面两条命令，然后激活项目的 CUDA Finger Policy 环境。采集使用 Python 3.10、MuJoCo 3.6.0、PyTorch 2.8.0+cu129、NumPy 1.26.4 和 SciPy 1.15.3。回放还需要 Pillow、ImageIO 的 FFmpeg 后端和 MuJoCo 渲染环境。Windows 回放使用微软雅黑，Linux 回放使用 Noto Sans CJK。[主方法环境](../README.md) · [手指策略环境](../../finger_policy/README.md)

```bash
hf download FerryZh/full-hand-active --repo-type dataset --revision PARK --include "park/inputs/*" --local-dir park-download
python -m PARK.prepare --data park-download/park --inputs-only
```

在仓库根目录执行，给 `--out` 一个新的目录。第一条命令顺序采集原设置与微调两场，各 600 仿真秒，并生成各自的覆盖率、重建评分和网格。同一目录再次执行时会核对已有记录并复用。后两条命令生成耳部比较和同步视频。

```bash
python -m PARK.bunny run --out runs/bunny
python -m PARK.bunny report --out runs/bunny
python -m PARK.bunny replay --out runs/bunny
```

输出目录中的 `600s/seed-20261127/` 是原设置，`ear-recovery/measured-wrist/600s/seed-20261127/` 是微调。每场的 `native/` 保存实测姿态、触点、力与决策，`score/` 保存逐秒覆盖率和重建网格。对照图、CSV 和视频写入 `ear-recovery/measured-wrist/`。[原设置记录](https://huggingface.co/datasets/FerryZh/full-hand-active/resolve/main/park/supplemental/stanford-bunny/baseline-600s.zip) · [微调记录](https://huggingface.co/datasets/FerryZh/full-hand-active/resolve/main/park/supplemental/stanford-bunny/measured-wrist-600s.zip)

只想从已发布数据重算耳部指标或重做视频时，可以复制记录到工作目录，再执行 `report` 和 `replay`。用 Python 复制可在 Windows、Linux 和 macOS 使用同一条命令。

```bash
python -c "from shutil import copytree; copytree('PARK/bunny/recorded', 'runs/bunny-replay')"
python -m PARK.bunny report --out runs/bunny-replay
python -m PARK.bunny replay --out runs/bunny-replay
```
