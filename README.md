# MS COCO 目标检测模型复现、改进与消融分析

## 1. 项目介绍

第 5 组在 MS COCO 2017 上复现了 **YOLO11n**，用四组配置研究两项数据增强设置。扩大随机缩放范围能否提高检测精度？训练时多保留 5 轮 Mosaic 拼接，对不同尺寸的目标有什么影响？

我们使用全部 118,287 张 train2017 图像，从随机初始化训练 30 轮，再用 COCOeval 在全部 5,000 张 val2017 图像上评估。对照基线是本组训练的 E0。官方权重用于检查评估流程。

**主要发现**

本仓库仅展示随机种子 42 下的四组消融实验。与自训基线 E0 相比，单独扩大随机缩放范围（E2）使整体 AP 提高 1.38 个百分点，单独延长 Mosaic（E1）使整体 AP 降低 0.51 个百分点。每组只有一次训练，无法据此判断结果在不同随机初始化下是否稳定。

[第 5 组汇报 PPT](PPT/第5组.pptx) · [实验记录表](experiments/experiment_records.csv) · [结果分析报告](docs/report.md) · [模型权重](weights/)

## 2. 小组成员与分工

依据[第 5 组汇报 PPT](PPT/第5组.pptx) 第 8 页「团队协作与分工」，四位成员按实验流程分工。

| 成员 | 分工 | 工作内容 |
| --- | --- | --- |
| 陈世铨 | 实验 | 配置运行环境，准备 COCO 数据，完成基线训练与消融实验，保存权重、配置和日志。 |
| 虞王煜 | 复测 | 在完整 val2017 上复测各组检查点，保存 COCOeval 指标和运行日志。 |
| 陈添龙 | 资料整理 | 汇总配置、训练日志和复测表，核对数据来源、指标和组间差值。 |
| 古帅 | PPT 制作与演讲 | 制作汇报幻灯片，撰写讲稿，负责现场演讲。 |

各环节通过实验编号关联材料。例如，`E2-s42` 表示采用 E2 方案，随机种子固定为 42。

## 3. Baseline 模型选择与理由

实验设备是一张 16 GB 的 NVIDIA GeForce RTX 5070 Ti。为在单卡上完成四组全量训练，我们比较了以下模型的参数量、训练时间和现有代码支持。

| 候选模型 | 参数量 | 选型考虑 |
| --- | ---: | --- |
| [YOLO11n](https://docs.ultralytics.com/models/yolo11) | 约 260 万 | 官方提供 PyTorch 训练、预测和评估入口。四次全量训练实测共约 15.8 小时，平均每次约 3.9 小时。 |
| [YOLO11s](https://docs.ultralytics.com/models/yolo11) | 约 940 万 | 官方 COCO AP 更高，但参数量约为 11n 的 3.6 倍。本轮优先把训练时间留给配对实验。 |
| [RT-DETR-R50](https://github.com/lyuwenyu/RT-DETR) | 约 4,200 万 | 可用于比较端到端检测方法，但需要不同的模型与训练流程。 |

因此选择 YOLO11n，固定网络结构和训练预算，集中检验两项数据增强设置。表中的训练耗时只来自本组的 YOLO11n 实验。

## 4. 原始代码来源与许可证

| 来源 | 本项目的用法 | 许可与出处 |
| --- | --- | --- |
| [Ultralytics v8.4.0](https://github.com/ultralytics/ultralytics/tree/v8.4.0) | 使用官方 `yolo11n.yaml`、检测训练和验证入口，通过参数控制增强。 | [AGPL-3.0 许可原文](licenses/Ultralytics-AGPL-3.0.txt) |
| [pycocotools 2.0.11](https://github.com/ppwwyyxx/cocoapi) | 读取 COCO 标注和预测框，调用 `COCOeval` 计算 bbox 指标。 | [上游 FreeBSD 许可](https://github.com/ppwwyyxx/cocoapi/blob/master/license.txt) |
| [COCO 2017](https://cocodataset.org/#download) | 训练、终评和小目标可视化。 | [数据使用条款](https://cocodataset.org/#termsofuse)及[样例图像来源](licenses/figure_sources.md) |

本组编写了数据下载与校验、标签转换、训练与续训、批量消融、复测和归档检查脚本。四次训练记录的源码提交均为 [`579d9c5`](https://github.com/Bruce3q/COCO2017/commit/579d9c5e51fb40c7e70dce5a8a9417a33a1d52c6)。整理仓库时调整了文件路径、批量选择和复测入口，保留了原始提交号和实验记录。

## 5. 项目目录结构

查阅某次训练时，先在 [experiment_records.csv](experiments/experiment_records.csv) 中找到实验编号。以 `E2-s42` 为例，[配置](configs/E2-s42.yaml)、[训练命令](experiments/E2-s42/training-command.txt)、[逐轮结果](experiments/E2-s42/results.csv)、[终评结果](experiments/E2-s42/eval/metrics.json)和[权重](weights/E2-s42.pt)都用同一编号关联。

下面展开一次训练的目录。其余三次训练采用相同结构，压缩日志的名称和数量可能不同。

```text
COCO2017/
├── README.md                         # 项目概览、文件索引与复现命令
├── Github链接：httpsgithub.comBruce3qCOCO2017.txt # 项目 GitHub 仓库地址
├── requirements.txt                  # Python 依赖版本，PyTorch 单独安装
├── .gitignore                        # 排除本地环境、数据集和新运行输出
├── .gitattributes                    # Git 换行规则和二进制文件处理方式
├── src/
│   └── reproduce_yolo11n.py          # 数据准备、权重校验与 COCOeval 评分
├── scripts/
│   ├── download_coco_train.py        # 分段下载并校验训练集
│   ├── run_yolo11n_ablation.ps1      # 按实验表选择和批量运行实验
│   ├── run_yolo11n_full.ps1          # 单组训练、断点续训和末轮评估
│   ├── run_yolo11n_val.ps1           # 验证官方权重或指定检查点
│   ├── verify_peer.py                # 复测归档权重并计算与原记录的差值
│   └── check_submission.py           # 离线核对四组实验及其相对基线的差值
├── configs/
│   └── <实验编号>.yaml               # 四次训练各自的原始参数快照
├── experiments/
│   ├── experiment_records.csv        # 四次训练的配置、耗时、指标、路径与提交号
│   ├── E2-s42/                       # 以扩大随机缩放、种子 42 为例
│   │   ├── experiment.json           # 实验参数、GPU、数据清单哈希与 Git 提交号
│   │   ├── training-command.txt      # 实际执行的训练命令
│   │   ├── results.csv               # 各轮耗时、损失、验证指标和学习率
│   │   ├── train_*.stdout.log.gz     # 分阶段保存的训练控制台日志
│   │   └── eval/
│   │       ├── metrics.json          # 完整验证集上六项 AP 的终评结果
│   │       ├── validation.log        # 推理过程、图像数和验证输出
│   │       ├── cocoeval.log          # COCOeval 的精度与召回率明细
│   │       ├── gpu-check.txt         # GPU 和 CUDA 运行检查
│   │       ├── pip-freeze.txt        # 评估时的 Python 软件包版本
│   │       └── weights-sha256.txt    # 本次评估所用权重的 SHA-256
│   ├── official/                     # 官方参考权重的本地评估结果
│   └── retests/                      # 历次复测日志、汇总和差值对比
├── weights/
│   ├── <实验编号>.pt                 # 四次自训的末轮权重
│   └── yolo11n.pt                    # 官方参考权重
├── results/
│   ├── ablation_summary.json         # 四组消融实验的差值、交互效应和样例明细
│   ├── paired_metrics.csv            # 种子 42 下 E2 与 E0 的六项指标差值
│   ├── paired_comparison.json        # E2 与 E0 的训练条件和比较结果
│   ├── e2_pause.json                 # E2-s42 第 2 轮后暂停的记录
│   ├── training_curves.png           # 种子 42 下四组训练的验证 AP 与损失曲线
│   └── small_object_examples.png     # 四组模型的小目标预测对照图
├── docs/
│   ├── report.md                     # 模型选型、基线复现、消融和负结果分析
│   └── team_contributions.md         # 小组分工、复测记录与交接方法
├── PPT/
│   └── 第5组.pptx                    # 第 5 组课程汇报，共 12 页，含演讲者备注
├── provenance/
│   └── manifests/
│       ├── train2017.txt             # 118,287 张训练图像的相对路径
│       └── val2017.txt               # 5,000 张验证图像的相对路径
└── licenses/
    ├── Ultralytics-AGPL-3.0.txt      # 上游代码许可证
    └── figure_sources.md             # 样例图像来源和许可信息
```

### 本地运行时生成的目录

| 路径 | 用途 |
| --- | --- |
| `.envs/yolo11/` | 按下文命令创建的 Conda 环境。 |
| `datasets/downloads/` | 存放 COCO 官方 ZIP 归档。 |
| `datasets/coco/` | 数据准备脚本生成的图片、标注、YOLO 标签、图像清单和本机 YAML。 |
| `runs/` | PowerShell 训练和验证脚本生成的新检查点、日志与评估结果。 |
| `reproduction_runs/<运行编号>/` | `verify_peer.py` 每次复测生成的 `summary.json`、预测文件及分组日志。 |

这些目录由本机准备或运行时生成，已在 `.gitignore` 中排除。仓库随附的原始记录保存在 [experiments/](experiments/)。

## 6. 环境配置与依赖安装

### 仅检查已归档的结果

从仓库根目录运行下列命令。第一条使用 Python 3.11 或更高版本的标准库，第二条需要 PowerShell 7。两条都不需要下载 COCO 或安装 PyTorch。

```powershell
python .\scripts\check_submission.py
.\scripts\run_yolo11n_ablation.ps1 -DryRun
```

第一条核对权重、数据清单、逐轮耗时和终评指标，并输出各组相对 E0 的 AP 变化。第二条预览种子 42 下的 E0 至 E3 四组训练任务。

### 安装训练与复测环境

原实验使用 Windows、Python 3.12.16、PyTorch 2.11.0+cu130、torchvision 0.26.0+cu130 和 Ultralytics 8.4.0。完整版本见[环境记录](experiments/E0-s42/eval/pip-freeze.txt)。下文命令在仓库根目录的 PowerShell 7 中运行，需要 Conda 和支持相应 CUDA 版本的 NVIDIA 驱动。

```powershell
conda create --yes --prefix ".\.envs\yolo11" python=3.12.16 pip
$py = Join-Path $PWD '.envs\yolo11\python.exe'
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
& $py -m pip install -r .\requirements.txt
& $py -m pip check
$env:YOLO_CONFIG_DIR = $PWD.Path
$env:YOLO_AUTOINSTALL = 'false'
```

重新打开终端后，需重新设置 `$py` 和两项环境变量。只在 CPU 上复测时，安装 PyTorch 的命令使用 `https://download.pytorch.org/whl/cpu` 作为索引，并将复测命令中的 `--device auto` 改为 `--device cpu`。PowerShell 训练及官方权重评估脚本使用 Windows GPU 环境。

## 7. COCO 2017 数据集准备

### 验证集和标注

先创建 `datasets/downloads/`。从[官方数据页](https://cocodataset.org/#download)下载下表前两份归档，保留 ZIP 文件名并放到该目录。已有原始归档可直接复用。

```powershell
New-Item -ItemType Directory -Force -Path .\datasets\downloads | Out-Null
```

| 官方归档 | SHA-256 |
| --- | --- |
| [val2017.zip](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/zips/val2017.zip) | `4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05` |
| [annotations_trainval2017.zip](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) | `113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268` |
| [train2017.zip](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/zips/train2017.zip) | `69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929` |

用 `Get-FileHash` 核对上表中的 SHA-256，再生成验证集标签、图像清单和本机配置。

```powershell
Get-FileHash .\datasets\downloads\*.zip -Algorithm SHA256
& $py .\src\reproduce_yolo11n.py prepare
```

只复测已归档的权重时，到这里即可。`configs/` 中的 YAML 是训练时的参数快照，包含原机路径。运行时使用 `datasets/coco/` 下新生成的 YAML，移动仓库后需要重新生成。

### 从头训练所需的训练集

完整下载和解压约需 40 GB，另需为训练输出预留空间。下载脚本会校验已有的 `train2017.zip`，缺少时分段下载。第二条命令先生成标签和清单，训练入口随后解压并核验 118,287 张图片。

```powershell
& $py .\scripts\download_coco_train.py
& $py .\src\reproduce_yolo11n.py prepare --split train2017 --labels-only
```

## 8. Baseline 训练与评估

E0 从 `yolo11n.yaml` 随机初始化，使用 `pretrained=False`。输入为 640 × 640，训练 30 轮，batch 为 32，优化器为 SGD，初始学习率为 0.01，开启 AMP。默认 `close_mosaic=10`、`scale=0.5`。

**复测已有基线权重**只需验证集和标注。首条命令复测自训 E0，第二条可选命令用于核对官方参考权重。

```powershell
& $py .\scripts\verify_peer.py --case E0 --seed 42 --device auto
.\scripts\run_yolo11n_val.ps1 -RunName official_reference
```

**重新训练基线**需要准备完整训练集。训练完成后，脚本会自动评估末轮的 `last.pt`。

```powershell
.\scripts\run_yolo11n_ablation.ps1 -Case E0 -Seed 42 -Prefix study
```

本次新训练的权重位于 `runs/study_E0-s42/weights/last.pt`，终评结果位于 `runs/study_E0-s42_val/metrics.json`。`verify_peer.py` 始终读取 `weights/` 下的归档权重。若要单独复测新训练的模型，可执行以下命令，并为每次评估使用新的 `-RunName`。

```powershell
.\scripts\run_yolo11n_val.ps1 -RunName study_E0_check -Checkpoint .\runs\study_E0-s42\weights\last.pt
```

终评对全部 5,000 张验证图像使用 FP32、输入 640、batch 16、置信度阈值 0.001、NMS IoU 0.70 和每张图最多 300 个检测框。AP 为 IoU 从 0.50 到 0.95、步长 0.05 的十个阈值上的平均精度，AP50 和 AP75 分别取单个阈值。

## 9. 各成员改进方案与代码修改说明

### 小组改进方案

第 5 组设计了两项数据增强实验。Mosaic 将四张图片拼成一张，延长启用时间可以增加模型接触不同背景组合的机会，但会缩短末段的单图训练时间。扩大随机缩放范围则让同一类目标以更多尺寸出现。为了分离两者的影响，我们固定 YOLO11n 的网络结构与损失函数，只调整训练增强参数。

| 配置 | `close_mosaic` | 启用 Mosaic 的轮次 | `scale` | 随机缩放范围 | 相对 E0 的变化 |
| --- | ---: | --- | ---: | --- | --- |
| [E0](configs/E0-s42.yaml) | 10 | 第 1–20 轮 | 0.5 | 0.5–1.5 倍 | 基线 |
| [E1](configs/E1-s42.yaml) | 5 | 第 1–25 轮 | 0.5 | 0.5–1.5 倍 | 只延长 Mosaic |
| [E2](configs/E2-s42.yaml) | 10 | 第 1–20 轮 | 0.7 | 0.3–1.7 倍 | 只扩大随机缩放 |
| [E3](configs/E3-s42.yaml) | 5 | 第 1–25 轮 | 0.7 | 0.3–1.7 倍 | 组合两项改动 |

`close_mosaic` 表示末尾关闭 Mosaic 的轮数。将它从 10 改为 5，切回单图训练的时间就从第 21 轮推迟到第 26 轮。`scale` 控制随机缩放幅度，取 0.7 时图像可缩小到 0.3 倍或放大到 1.7 倍。四组都固定 `mosaic=1.0`，关闭 MixUp、CutMix 和 Copy-Paste。

### 代码实现与成员工作

[批量实验脚本](scripts/run_yolo11n_ablation.ps1)读取实验表的 `close_mosaic` 和 `scale` 两列，传给[单组训练脚本](scripts/run_yolo11n_full.ps1)的 `-CloseMosaic` 和 `-Scale`，后者再把参数交给 Ultralytics。各成员承担的工作及对应材料如下。

| 成员 | 在改进与验证环节承担的工作 | 对应代码或材料 |
| --- | --- | --- |
| 陈世铨 | 在统一训练设置下运行 E0–E3，保存各组配置、检查点和逐轮数据。 | [训练入口](scripts/run_yolo11n_full.ps1)、[配置快照](configs/)、[训练记录](experiments/) |
| 虞王煜 | 使用同一套验证集和评分流程复测权重，记录六项 AP 和运行环境。 | [权重复测](scripts/verify_peer.py)、[COCOeval 评分](src/reproduce_yolo11n.py)、[复测归档](experiments/retests/) |
| 陈添龙 | 汇总训练和复测结果，检查各项指标与单因素对照差值。 | [复测差值](experiments/retests/retest_comparison.json)、[配对结果](results/paired_metrics.csv) |
| 古帅 | 将选型、实验设计、关键对照和负结果整理为图表和讲稿，完成汇报。 | [第 5 组汇报及演讲者备注](PPT/第5组.pptx) |

## 10. 改进模型训练与评估

已完成第 7 节训练集准备后，按需运行以下命令。每条命令都会训练一组，并自动评估新生成的末轮权重。

```powershell
# E1 延长 Mosaic
.\scripts\run_yolo11n_ablation.ps1 -Case E1 -Seed 42 -Prefix study
# E2 扩大随机缩放
.\scripts\run_yolo11n_ablation.ps1 -Case E2 -Seed 42 -Prefix study
# E3 组合两项改动
.\scripts\run_yolo11n_ablation.ps1 -Case E3 -Seed 42 -Prefix study
```

下面两条命令分别用于复测 E2 和复测全部四组自训权重。两种方式都使用种子 42 的归档记录。

```powershell
& $py .\scripts\verify_peer.py --case E2 --seed 42 --device auto
& $py .\scripts\verify_peer.py --device auto
```

每次复测在 `reproduction_runs/<运行编号>/summary.json` 中记录设备、软件版本、检查点摘要、图像数量和指标差值。交叉复测时用 `--operator` 填写实际复测人。显存不足时可使用 `--batch 8`，比较结果时应注明批量变化。

## 11. 消融实验运行方法

四组实验的随机种子都固定为 42。前两行通过单因素对照分离各项改动的影响，最后一行比较组合效果。

| 要回答的问题 | 对照组与实验组 | 固定条件 |
| --- | --- | --- |
| 延长 Mosaic 有何影响？ | E0 → E1、E2 → E3 | 分别固定 `scale=0.5` 和 `0.7` |
| 扩大缩放有何影响？ | E0 → E2、E1 → E3 | 分别固定 `close_mosaic=10` 和 `5` |
| 两项改动叠加后如何？ | E0 → E3 | 比较组合的总效果，不能据此分离单项贡献 |

```powershell
# 只预览种子 42 的四组任务
.\scripts\run_yolo11n_ablation.ps1 -Seed 42 -Prefix study -DryRun
# 执行种子 42 的完整消融
.\scripts\run_yolo11n_ablation.ps1 -Seed 42 -Prefix study
```

默认随机种子为 42。同一前缀和参数会复用已完成的结果或从检查点续训。希望重新独立训练时请更换前缀。

`E2-s42` 曾在第 2 轮后[恢复训练](results/e2_pause.json)，恢复过程可能影响后续数据加载的随机序列。

## 12. 实验结果对比

### 官方参考与自训基线

| 来源 | AP（%） | AP50（%） | AP75（%） |
| --- | ---: | ---: | ---: |
| [YOLO11n 官方发布值](https://docs.ultralytics.com/models/yolo11) | 39.50 | — | — |
| [官方权重本机复测](experiments/official/metrics.json) | 39.42 | 55.27 | 42.83 |
| E0-s42 自训权重复测（PPT 第 4 页） | 23.60 | 34.90 | 25.43 |

本机复测官方权重的 AP 与发布值相差 0.08 个百分点。自训 E0-s42 低 15.90 个百分点。官方检查点记录的训练预算为 600 轮，本组使用 30 轮，批量和优化器也有差异，现有实验无法单独量化每个因素的影响。

### 第 5 组汇报中的四组复测

下表与 [PPT 第 10 页](PPT/第5组.pptx) 一致，单位为百分比。AP_S、AP_M、AP_L 分别表示小、中、大目标的 AP。粗体标出种子 42 下四组中最高的整体 AP 和小目标 AP。

| 实验编号 | AP | AP50 | AP75 | AP_S | AP_M | AP_L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0-s42 | 23.6000 | 34.8957 | 25.4333 | 10.8066 | 25.8051 | 33.5932 |
| E1-s42 | 23.0874 | 34.2036 | 24.9972 | 10.9908 | 25.4431 | 32.6526 |
| E2-s42 | **24.9767** | 36.3044 | 27.0887 | **11.9815** | 28.2327 | 36.7176 |
| E3-s42 | 24.8502 | 36.1668 | 27.0179 | 11.8057 | 28.1033 | 36.1279 |

- **扩大缩放**　在种子 42 下，E2 相对 E0 的 AP 提高 1.38 个百分点，AP_S 提高 1.17 个百分点。延长 Mosaic 后再扩大缩放，E3 相对 E1 的 AP 仍提高 1.76 个百分点。
- **延长 Mosaic**　E1 相对 E0 的 AP 下降 0.51 个百分点，大目标 AP 下降 0.94 个百分点。E3 相对 E2 的 AP 下降 0.13 个百分点。普通单图训练时间缩短可能是原因之一，尚需额外对照确认。

### 原始终评与 PPT 复测的差异

[四组训练的原始终评记录](experiments/experiment_records.csv)与 PPT 复测共可对照 24 项指标。[最大绝对差](experiments/retests/retest_comparison.json)为 0.014576 个百分点，出现在 E0-s42 的 AP75。该项原始值为 25.418722%，PPT 复测值为 25.433298%。下表保留原始终评数值，便于核对。

<details>
<summary>展开查看四次训练的原始终评结果（%）</summary>

| 实验编号 | AP | AP50 | AP75 | AP_S | AP_M | AP_L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [E0-s42](experiments/E0-s42/eval/metrics.json) | 23.5981 | 34.8950 | 25.4187 | 10.8004 | 25.8047 | 33.5943 |
| [E1-s42](experiments/E1-s42/eval/metrics.json) | 23.0855 | 34.2018 | 24.9947 | 10.9938 | 25.4428 | 32.6524 |
| [E2-s42](experiments/E2-s42/eval/metrics.json) | 24.9783 | 36.3048 | 27.0910 | 11.9797 | 28.2293 | 36.7230 |
| [E3-s42](experiments/E3-s42/eval/metrics.json) | 24.8493 | 36.1658 | 27.0166 | 11.8019 | 28.1038 | 36.1242 |

</details>

![种子 42 下 E0 至 E3 的逐轮验证 AP 和训练框回归损失](results/training_curves.png)

图中的 AP 来自 Ultralytics 每轮验证日志。上表中的终评使用末轮权重和独立的 COCOeval 评分。另见[四组小目标预测样例](results/small_object_examples.png)和[样例出处](licenses/figure_sources.md)。

## 13. 模型权重下载

仓库已包含全部五个 `.pt` 文件。克隆仓库或解压提交包后可直接使用。在 GitHub 上单独下载时，打开表中对应文件，点击 **Download raw file**，按原文件名保存至 `weights/`。

| 模型 | 种子 42 |
| --- | --- |
| E0 基线 | [E0-s42.pt](weights/E0-s42.pt) |
| E1 延长 Mosaic | [E1-s42.pt](weights/E1-s42.pt) |
| E2 扩大缩放 | [E2-s42.pt](weights/E2-s42.pt) |
| E3 组合改动 | [E3-s42.pt](weights/E3-s42.pt) |

[官方参考权重 yolo11n.pt](weights/yolo11n.pt) 用于评估流程校验。自训权重的 SHA-256 可在实验表的 `checkpoint_sha256` 列核对。

```powershell
Get-FileHash .\weights\E2-s42.pt -Algorithm SHA256
& $py .\src\reproduce_yolo11n.py verify-weights
```

## 14. 实验记录与结果分析文档

| 查阅内容 | 对应材料 |
| --- | --- |
| 实验编号、参数、GPU、耗时、种子、提交号和指标 | [实验记录总表](experiments/experiment_records.csv) |
| 基线差距、消融、负结果、局限与下一步验证 | [结果分析报告](docs/report.md) |
| 四人分工与交叉复测方法 | [团队分工与复测记录](docs/team_contributions.md) |
| 单因素效应与组合效果 | [四组消融统计](results/ablation_summary.json) · [E2 与 E0 的差值](results/paired_metrics.csv) · [比较明细](results/paired_comparison.json) |
| 复测记录 | [四组同机复测](experiments/retests/fullval_retest_summary.json) · [PPT 数据核对](experiments/retests/retest_comparison.json) |
| 课堂汇报 | [第 5 组汇报 PPT（含演讲者备注）](PPT/第5组.pptx) |
| 训练时的代码和数据清单 | [原始训练提交](https://github.com/Bruce3q/COCO2017/commit/579d9c5e51fb40c7e70dce5a8a9417a33a1d52c6) · [训练集清单](provenance/manifests/train2017.txt) · [验证集清单](provenance/manifests/val2017.txt) |

## 15. 参考文献

1. Lin, T.-Y., et al. [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312). ECCV, 2014.
2. Ultralytics. [YOLO11 模型、参数量与 COCO 基准结果](https://docs.ultralytics.com/models/yolo11)。
3. Zhao, Y., et al. [DETRs Beat YOLOs on Real-time Object Detection](https://github.com/lyuwenyu/RT-DETR). CVPR, 2024.
4. Ultralytics. [数据增强指南](https://docs.ultralytics.com/guides/yolo-data-augmentation)、[v8.4.0 数据增强实现](https://github.com/ultralytics/ultralytics/blob/v8.4.0/ultralytics/data/augment.py)和[训练调度实现](https://github.com/ultralytics/ultralytics/blob/v8.4.0/ultralytics/engine/trainer.py)。
5. COCO API. [pycocotools 的 COCOeval 评估实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)。
