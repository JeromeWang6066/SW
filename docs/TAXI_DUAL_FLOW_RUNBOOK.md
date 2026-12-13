# 实验 35 · 复现与核对

[固定协议](TAXI_DUAL_FLOW_PLAN.md)规定训练矩阵、时间预算、评价分母和判定规则。下面的命令在项目根目录和已激活的 Python 环境执行。数据沿用 [DATA.md](DATA.md)，每座城市需同时提供命名明确的 Taxi 上车和下车数组。真实运行使用单卡 CUDA。安装 requirements.txt 及 pytest 后可在 CPU 上运行合成测试。

[结果解读](profiles/taxi_dual_flow/findings.md) · [完整报告](profiles/taxi_dual_flow/README.md) · [误差尺度](profiles/taxi_dual_flow/scale.md)

## 执行顺序

只检查已经发布的表时，从根目录运行 `python scripts/35_verify_taxi_scores.py`。这个独立脚本只依赖 Python 标准库，重算每个分组的均值和样本标准差、配对差，核对日期和流量切片能否还原总误差。它不重建神经网络预测或重抽置信区间。

本机有原始 DC 数组（`data/raw/crosstres_extract/DC/TaxiDC_{pickup,dropoff}.npy`）和对应的微调历史、测试预测缓存时，可再运行 `python scripts/35_replay_taxi_checks.py`。脚本只读，使用 NumPy 独立解仿射系数、重放投票和日内反馈，并按抽中日期的次数加权重算区间。它核对本次完整配对的 P0、P4、P6、P8、P9 共 400 个全时段指标（两种真值）和 8 组比较的 MAE、RMSE 区间，不调用项目训练或评分代码。

全量重新训练应使用独立的实验副本，起点可取提交 `9d7d224`（尚未写入首轮验证锁）。保留已经发表的文件。不同运行的权重和历史预测哈希可能不同，已有锁会拒绝被不同内容覆盖。

```sh
python -m pytest -q tests
python -u scripts/35_taxi_dual_flow.py --stage preflight
python -u scripts/35_taxi_dual_flow.py --stage prepare --seed 42
python -u scripts/35_taxi_dual_flow.py --stage prepare
```

- 预检核对 6 个数组、任务唯一性和两份历史上车微调的验证误差。历史回归使用本机原有的 finetune_ny2dc.pt、finetune_chi2dc.pt 和 logs 中对应的 G1C 日志，来源必须可信。旧模型不参与新训练。
- prepare 依次执行 train、export-val、calibrate，也可逐阶段运行。首次只执行 42，共 30 项训练。先核对 pilot.json，再启动全量。完整矩阵共 150 项。已完成任务会核验参数、数据和权重哈希后跳过。若进程中断，重新执行同一条命令，未完成的单项从原种子重启。同一输出目录禁止并行启动多个写入进程。
- 独立教师按流量、种子、源城匹配。迁移指定 DC 的掩码。优化器只更新学生，KD 教师保持 eval。训练批量为 8，验证和测试推理批量为 64。各任务用对应种子的独立 PyTorch 生成器打乱训练窗。GPU 算法可能存在微小运行差异。
- 验证只缓存逐日校正需要的微调历史，时间范围 [5592,7344)。锁包含模型、历史和代码指纹，以及每一组触发数、斜率分子、分母和是否采用。检查完整 validation.json 后保存其版本，再用控制台输出的完整 validation lock 签名评分。

```sh
python -u scripts/35_taxi_dual_flow.py --stage score-test --lock <完整签名>
python -u scripts/35_taxi_dual_flow.py --stage report --lock <同一签名>
```

## 文件约定

本地输出在 checkpoints/taxi_dual_flow 和 logs/taxi_dual_flow 下。任务路径含通道、种子、城市、方法及蒸馏权重。训练日志记录验证曲线、耗时、掩码和教师指纹，历史和测试缓存分开。只在核验锁后做正式测试推理。报告命令还会生成本地 summary.csv。

可公开的结果写到 docs/profiles/taxi_dual_flow。pilot.json 和 validation.json 是验证阶段记录。runs.json 含每个模型、通道和种子的分组分数，源城教师在各自城市测试。确定性基线只算一次，seed 字段记为 0。P0 即 T2，避免重复计入。results.json 中数组的顺序为 MAE、RMSE，avg.values 按种子升序。缺失配对不补值。README.md、scale.md 和 comparison.png 从聚合记录生成。

## 文献参照 · DC Taxi 三天

下表抄录 [Jin 等，KDD 2022，Table 1](https://home.cse.ust.hk/~kaichen/papers/CrossTReS-kdd22.pdf) 的上下车平均误差，仅作数量级参照。旧版 [PAPER_COMPARISON.md](PAPER_COMPARISON.md) 中本项目的数值仅涵盖上车。第 35 号实验在 DC 上有相同的三天训练标签预算和两个预测通道，源城训练方式、模型及动态校正使用的历史观测仍有差异。

|原文方法|源城|MAE|RMSE|
|---|---|---:|---:|
|ARIMA|—|1.81|5.20|
|ST-Net|—|3.82|6.83|
|Fine-Tuning|NY|1.723|4.675|
|Fine-Tuning|CHI|1.700|4.566|
|CrossTReS|NY|1.577|4.326|
|CrossTReS|CHI|1.558|4.271|
|CrossTReS-Mem|NY|1.542|4.211|
|CrossTReS-Mem|CHI|1.518|4.241|

## 查看训练进度

从项目根目录在 PowerShell 执行以下命令。分母为 150。验证历史、逐点预测和测试缓存都不计入训练完成数。教师每轮有 5898 个训练窗口，DC 模型每轮只有 72 个，所以两类任务的耗时差别很大。

```powershell
Get-ChildItem logs/taxi_dual_flow/*/seed*/*.json -File |
    Where-Object { $_.Name -notmatch '\.(history|test)\.json$' } |
    ForEach-Object { Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json } |
    Where-Object { $_.status -eq 'trained' } |
    Group-Object { $_.identity.job.seed } | Select-Object Name, Count
```
