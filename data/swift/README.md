# SWIFT 论文实验

论文中的主方法在代码和记录中称为 **PARK**。数据以物体、运动预算和初态配对。五个物体各使用一个种子，梨为 20261120，其余四个为 20261122。C25 表示实触点 25 mm 测地邻域的面积占比，F@5 表示 5 mm 容差的表面重建 F 分数。

## 查找结果

| 论文位置 | 记录与比较方法 | 结果文件 |
| --- | --- | --- |
| 图 1 | Stanford Bunny 原设置和实测腕姿重规划，各一次 600 秒仿真 | [Bunny 对比](bunny/comparison.csv) · [复触代码](../../PARK/bunny/) |
| 表 I、图 3 | 五物体各自独立采集 240 秒和 600 秒，合计 10 场 PARK 试验 | [逐物体评分](park/scores.csv) · [信息收益](park/information-summary.csv) |
| 表 II、图 4 | PARK 与 Khadivar 等人的 AUDE 按各物体的相同运动时刻比较。取 600 秒预算下的配对行 | [配对评分](aude/matched-motion.csv) · [网格路径和摘要](aude/reconstruction-600s.json) · [终止证据](aude/termination-evidence.json) |
| 图 5a | 五物体、两种方法的 100 Hz 累积信息曲线。AUDE 触发重试上限时保留实际终点 | [曲线](information-600s/curves.npz) · [时间与来源](information-600s/provenance.json) · [规划统计](aude/planning-and-information.csv) |
| 图 5b | 无可达性、正运动学工作空间（FK）和接触概率密度（KDE）各 5 场，均为 240 秒 | [逐场](reachability/main-240s-trials.csv) · [均值](reachability/main-240s-means.csv) · [评分代码](../../PARK/q4/table_i_240/results.py) |
| 表 III | 固定手指名义关节角的被动 MCC 与 Finger Policy 加 MCC，按同一初态和种子配对 | [逐场](mcc/trials-240s.csv) · [均值](mcc/means-240s.csv) · [评分代码](../../PARK/passive_mcc_results.py) |

图 5b 的 KDE 和表 III 的 Finger Policy 都使用表 I 的五场 240 秒主试验。另有 15 条独立对照轨迹，每组 5 条。表 II 的 AUDE 以物理执行时间计时，规划时冻结仿真。五个物体的共同评分终点依次为咖啡罐 188.56 秒、饼干盒 347.28 秒、芥末瓶 104.97 秒、漂白剂瓶 600 秒、梨 40.98 秒。同一次 AUDE 运行保存 240 秒和 600 秒两个窗口。已有的 [PARK 历史三方法比较](../../PARK/README.md) 使用另一套 AUDE 计时协议。

## 从 GitHub 还原数据

在仓库根目录执行。仅核对表 I–III 和图 5b 的数值、种子及试验对应关系时，使用 Python 3.10 或更高版本的标准库即可。

```bash
python scripts/verify_swift.py
```

完整还原需要 [SWIFT 数据发布页](https://github.com/FerryRain/Hand_Compliance_Control/releases/tag/swift-paper-v1) 的 5 个 ZIP 和 [PARK 数据发布页](https://github.com/FerryRain/Hand_Compliance_Control/releases/tag/PARK) 的 3 个 ZIP。下载到同一目录，也可直接使用 GitHub CLI。

```bash
gh release download swift-paper-v1 -R FerryRain/Hand_Compliance_Control -p "SWIFT-*.zip" -D swift-download --skip-existing
gh release download PARK -R FerryRain/Hand_Compliance_Control -p PARK-inputs.zip -p PARK-formal-240s.zip -p PARK-formal-600s.zip -D swift-download --skip-existing
python scripts/verify_swift.py --restore swift-download
python -m PARK verify
python -m PARK.bunny verify
```

[SWIFT 清单](archives.json) 列出 5 个包内 609 个文件的 SHA-256。[PARK 清单](park-release.json) 固定 3 个外层包，[原始分包清单](../../PARK/archives.json) 固定模型、运行输入和 10 场正式试验。还原时遇到内容不同的同名文件会停止。之后可以用 `python scripts/verify_swift.py --recordings` 离线复查。

## 从记录复算

按 [PARK 环境](../../PARK/README.md) 和 [Finger Policy 环境](../../finger_policy/README.md) 安装依赖。网格重建使用 CUDA，出图还需 Matplotlib。下面各命令在还原数据后运行。

```bash
python -m PARK.q4.verify_fk
python -m PARK.q4.table_i_240.results
python -m PARK.passive_mcc_results --seconds 240
python -m aude_leap_reproduction.motion_compare
python -m aude_leap_reproduction.paper_metrics
python -m aude_leap_reproduction.paper_figures
```

图 5b 和表 III 的复算结果分别位于 `outputs/PARK/q4/no-reachability/` 和 `outputs/PARK/passive-mcc/`。AUDE 的配对网格重算写入 `outputs/aude-leap-motion-clock/recomputed/`。论文统计从原始归档读取评分和轨迹，写入同级的 `paper-recomputed/`。图 4 和图 5 的复现图在 `output/pdf/swift-fig*`，视角和版式可与论文排版不同。

## 重新采集

[主试验入口](../../PARK/README.md) 支持指定独立输出目录。消融入口默认复用已存在的原生记录。要重新采集，请在单独的干净检出中仅还原 PARK 输入和正式对照，再运行所需的消融。以下命令以咖啡罐为例。

```bash
python -m PARK.q4.rollout --method fk --object coffee --seconds 240
python -m PARK.q4.table_i_240.no_reachability --object coffee
python -m PARK.passive_mcc --object coffee --seconds 240
```

AUDE 重新采集还需使用 SWIFT-AUDE.zip 内的 LEAP 输入和[上游仓库](https://github.com/epfl-lasa/object_exploration/tree/d89a6941fec699768e64fb6acc07439ab822e59f)中的旋转函数。下面在独立目录生成新记录。上游路径拼写沿用采集代码。归档的源码摘要见[采集记录](aude/acquisition-sources.json)，此处的适配代码从当前仓库导入共享模块。

```bash
git clone https://github.com/epfl-lasa/object_exploration.git .tmp/acitive-02-aude-upstream
git -C .tmp/acitive-02-aude-upstream checkout --detach d89a6941fec699768e64fb6acc07439ab822e59f
python -m aude_leap_reproduction.motion_clock --object coffee --seconds 600 --output runs/aude
```

将 `coffee` 依次替换为 `cracker`、`mustard`、`bleach` 和 `pear`。五物体齐备后运行 `python -m aude_leap_reproduction.motion_compare --root runs/aude`。

## I01 与 I04 的关系

- **I01-A** 在独立规划的腕轨上评估手指贴合。[运行入口](../../scripts/run_i01_a.ps1) 包括腕轨生成、公平配对和统计。PARK 的 20 段接触记录中有 13 段来自 I01-A，分为训练 7 段、验证 3 段、测试 3 段。还原后的 `outputs/PARK/models/planner/episodes.csv` 和 `outputs/PARK/training-episodes/index.json` 可用于核对来源。
- **I01-B（原 I04-C）** 使用腕指联合规划生成的同一腕轨，比较手指 IK、Finger Policy 和被动 MCC。PARK 复用[手指策略配置](../i01-b/finger_policy.json)。[复现说明](../../Module/I04_C_END_TO_END.md) 包含原始腕轨生成和前两组基准命令。[运行入口](../../scripts/run_i04_c.ps1) 保持原来的四个默认分支。下面的命令显式选择被动 MCC，并把对比结果写入单独目录。
- **I04-A/B** 是已知物体几何下的历史遍历试验。[运行入口](../../scripts/run_i04_ab.ps1) 和[保留记录](../../Module/I04_AB_RETAINED.md) 覆盖仿真、回放和校验。使用 Git LFS 还原依赖后，执行 `python -m Module.i04_geometric_traversal.retained_ab verify --code-only` 可核对代码和运行输入。

在完成 I01-B 原始基准后，用同一个 `common_wrist.npz` 和包含 `fixed-mcc_r01`、`fixed-dp_r01` 等原始试次的目录运行。以下示例沿用 [I01-B 说明](../../Module/I04_C_END_TO_END.md) 的 PowerShell 变量。

```powershell
$Passive = "runs/i01-b-passive"
.\scripts\run_i04_c.ps1 -Python $PolicyPython benchmark suite --root $Passive --wrist $Wrist --branches fixed-passive-mcc --repeats 2
& $PolicyPython -m Module.i04_geometric_traversal.i01_b_passive_report --root $Passive --archive $Trials --wrist $Wrist
```

论文表 III 采用五物体主动探索试验。I01-B 的固定腕轨对比只用于历史实验复现。
