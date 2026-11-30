# PARK 实验数据

Hugging Face 保存原生轨迹、决策日志、重建网格和视频。正式实验在咖啡罐、饼干盒、芥末瓶、漂白剂瓶和梨上分别独立运行 240 秒和 600 秒。梨使用种子 20261120，另四个物体使用 20261122。[240 秒档案](https://huggingface.co/datasets/FerryZh/full-hand-active/tree/PARK/park/formal/240s) · [600 秒档案](https://huggingface.co/datasets/FerryZh/full-hand-active/tree/PARK/park/formal/600s) · [正式发布的逐物体评分](scores.csv)

每场的 `native/trace.npz` 保存 100 Hz 位姿、实触点和载荷，`native/global-plans.jsonl` 记录全局规划决策，`score/` 提供逐秒覆盖率、重建得分和对应 PLY 网格。[正式数据下载与核验](README.md#下载与核验)

| 补充试验 | 运行条件 | 数据 |
| --- | --- | --- |
| Stanford Bunny | 种子 20261127。原设置和实测腕姿复触各运行 600 秒 | [数据与同步视频](https://huggingface.co/datasets/FerryZh/full-hand-active/tree/main/park/supplemental/stanford-bunny) · [代码使用说明](bunny/README.md) |
| 梨 | 新种子 20261127，PARK 独立采集 240 秒和 600 秒 | [原生轨迹和评分](https://huggingface.co/datasets/FerryZh/full-hand-active/tree/main/park/supplemental/pear-seed-20261127) |
| YCB 午餐肉罐 | 种子 20261125，PARK 原控制器运行 600 秒 | [冻结输入、诊断和评分](https://huggingface.co/datasets/FerryZh/full-hand-active/tree/main/park/supplemental/potted-meat-can) |
