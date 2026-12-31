# 破损零件的点云补全与三维重建质量评估

> Point Cloud Completion and Reconstruction Quality Assessment for Damaged Industrial Parts
> 2026 · 点云几何处理与三维重建质量评估 · 应用型研究项目
>
> 在线仓库：<https://github.com/Christurbo-M/pointcloud-completion-quality>

本项目以「点云缺失率」为唯一自变量，在 6 档缺失率（0%、10%、20%、30%、40%、50%）× 72 个合成工业零件上做配对扰动实验，并用 4 个真实三维件（20 份采样）做外部效度验证。工程包含：

- **PointNet 分类器**（PyTorch，含简化 T-Net，从零训练）：`pointnet_torch.py`；另有纯 NumPy 轻量对照后端 `pointnet_numpy.py`；
- **KNN 均值补全基线**（k=8，另有 PCA / 平面投影备选）：`step3_completion.py`；
- **评价指标**：Chamfer 距离（CD）、32³ 体素 IoU、几何精度（tol=0.05）与分类准确率：`step4_evaluation.py`；
- **真实件补充验证**：`validate_real_parts.py`，说明见 `REAL_DATA_VALIDATION.md`；
- **交互式 Notebook**：`pointcloud_completion.ipynb`（报告结果的直接来源，2026-12-17 运行）。

## 结果速览

主实验：72 个样本 × 6 档缺失率 = 432 次配对评估；数值来自 `results/summary_by_rate.csv`（与报告表 6 一致）。

| 缺失率 | CD ↓ | IoU ↑ | 几何精度 ↑ | 分类准确率 ↑（分母 72） |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0.000000 | 1.0000 | 1.0000 | 97.22%（70/72） |
| 10% | 0.002742 | 0.9021 | 0.9640 | 86.11%（62/72） |
| 20% | 0.008679 | 0.8031 | 0.9249 | 83.33%（60/72） |
| 30% | 0.019510 | 0.7045 | 0.9209 | 79.17%（57/72） |
| 40% | 0.039801 | 0.6049 | 0.8443 | 73.61%（53/72） |
| 50% | 0.080551 | 0.5061 | 0.7986 | 63.89%（46/72） |

核心结论：

- **几何侧**：IoU 近似按 `IoU ≈ 1 − 0.987m` 线性下降，CD 近似幂律增长；缺失率 ≤ 30% 时 IoU ≥ 0.70、CD ≈ 0.02、几何精度 ≥ 0.92，可作为本实验设置下的可接受边界。
- **分类侧**：PointNet 准确率从 97.22% 单调降至 63.89%；KNN 均值补全把所有缺失点折叠到同一质心，并未真正恢复缺失曲面，退化主要来自缺失本身而非补全质量。
- **真实件补充验证**：4 个真实件 × 5 份采样与合成集趋势一致（30% 缺失时真实 CD=0.0206、IoU=0.7018）；但高细节的真实扫描螺栓明显更难（50% 时几何精度仅 0.50），聚合均值会掩盖逐件差异；6 类合成分类器对真实件属域外推理，不报告分类准确率。

## 仓库结构

```text
pointcloud-completion/
├── README.md                     # 本文件
├── LICENSE                       # MIT（代码部分）
├── requirements.txt
├── pointcloud_completion.ipynb   # 交互式实验 Notebook（报告结果来源）
├── 0_generate_dataset.py         # 合成数据集生成（Trimesh 程序化建模）
├── step1_sampling.py             # STL 表面采样 + 归一化
├── step2_corruption.py           # 空间相关缺失模拟（NaN 占位）
├── step3_completion.py           # KNN 均值 / PCA / 平面补全
├── step4_evaluation.py           # CD / 32³ 体素 IoU / 几何精度
├── step5_visualization.py        # 三联图、网格图、指标曲线
├── pointnet_torch.py             # PyTorch PointNet（TNet + PointNetClassifier）
├── pointnet_numpy.py             # 纯 NumPy 对照后端
├── run_experiment.py             # 命令行主流程（训练 → 6 档评估 → CSV / 图）
├── prepare_real_parts.py         # 4 个真实件 → 20 份点云（需原始原工作区源模型）
├── validate_real_parts.py        # 真实 vs 合成、分件汇总、分类器 OOD 检查
├── REAL_DATA_VALIDATION.md       # 真实件补充验证记录
├── data/
│   ├── labels.csv                # 72 个 STL 的类别映射
│   ├── meshes/                   # 生成器输出的 72 个 STL
│   ├── parts/                    # 同一份 STL 的副本（主流程读取此目录）
│   └── real_parts/               # real_clouds.npz（4 件 × 5 份）与 manifest.csv
├── results/                      # 主实验结果（metrics.csv、summary、模型、截图）
├── results_real/                 # 真实件验证结果
├── report/
│   ├── 课程设计报告.pdf
│   └── 课程设计报告.docx
└── docs/
    └── 论文清单.md               # 报告参考文献、复现范围与差异说明
```

## 快速开始

```bash
git clone https://github.com/Christurbo-M/pointcloud-completion-quality.git
cd pointcloud-completion-quality
pip install -r requirements.txt
```

数据已随仓库附带，可直接运行；如需重新生成合成集（可选）：

```bash
python 0_generate_dataset.py --per_class 12 --seed 42
```

主实验（与报告锁定的超参与随机种子一致：PyTorch / epochs=80 / batch=16 / lr=1e-3 / k=8 / seed=42）：

```bash
# 输出到 results_rerun/，不覆盖仓库内报告锁定的 results/
python run_experiment.py --backend torch \
    --missing_rates 0.0 0.1 0.2 0.3 0.4 0.5 \
    --num_points 1024 --epochs 80 --batch_size 16 --lr 1e-3 \
    --knn_k 8 --seed 42 --output ./results_rerun
```

真实件补充验证（直接使用随仓库的 `data/real_parts/` 与 `results/pointnet_model.npz`）：

```bash
python validate_real_parts.py
```

也可直接打开 `pointcloud_completion.ipynb` 按单元格运行。

环境：Python 3.11.17、NumPy 2.2.0、SciPy 1.14.1、Trimesh 4.5.3、Matplotlib 3.11.2、PyTorch 2.8.0+cu128；实测 GPU 为 NVIDIA GeForce RTX 3060（12.9 GB）。无 GPU 或只想验证流程时，可把 `--backend torch` 换为 `--backend numpy`（纯 NumPy 轻量实现，准确率明显低于 PyTorch 版，仅作对照）。

## 数据说明

- **合成集 SynthParts（报告中的 G4-SynthParts）**：6 类（shaft / flange / gear / washer / pin / bracket）× 12 件 = 72 个标准化 STL；每件采样 1024 点；训练/验证按 `val_split=0.15` 随机划分为 62 / 10（`seed=42`），未设独立测试集；缺失率实验在全部 72 件上进行，共 432 次评估。
- **真实件补充集**：`bolt`（Artec 真实扫描螺栓）、`simple_part`（真实机械零件）、`car_body`、`car_glb`（两件车身设计模型），每件面积加权采样 5 份 × 1024 点，共 20 份，均不属于合成 6 类。
- `data/meshes/` 与 `data/parts/` 内容完全相同：前者是生成脚本的输出目录，后者供主流程读取。

## 报告

完整报告见 `report/`：

- `report/课程设计报告.pdf`（最终排版，29 页：封面、评分摘要表、目录 + 正文 19 页）
- `report/课程设计报告.docx`（可编辑版）

报告共 11 节，含网络结构框图、训练算法、数据集、实验环境与步骤截图、量化结果与因果分析、真实件补充验证（8.9 节）以及代码清单。

## 复现范围与论文

本项目定位为**应用型**，核心复现对象为 **PointNet（CVPR 2017）** 主干：逐点共享 MLP（64→128→256→1024）→ 全局最大池化 → 全连接分类头（512→256→6），977,039 参数；为适配本任务对 T-Net 做了简化、输入点数改为 512，并在 6 类自建合成零件上从零训练。与原文的差异见报告 2.2 节与表 9。

其余引用文献（PointNet++、PCN、Achlioptas 等）为方法对照、指标来源、训练算法依据与背景综述，**未复现其网络**；逐篇标注见 `docs/论文清单.md`。受版权限制，论文原文 PDF 未随仓库分发，清单中给出了 arXiv / 官方下载链接。

## 复现注意事项

- `trimesh` 表面采样未固定其内部随机源，重新运行会有抽样波动：几何指标约 1–2%，分类准确率因重采样与重训练可达数个百分点（实测一次完整 CLI 复跑约 20 s，0% 分类准确率 0.944、50% 0.583，与报告锁定的 0.9722 / 0.6389 不同）。因此报告与表格锁定 2026-12-17 那次 Notebook 输出，仓库内 `results/` 请勿覆盖；复跑请输出到新目录。
- `run_experiment.py` 写出的 `summary_by_rate.csv` 列名为 `mean_cd, mean_iou, mean_geometric_acc, clf_accuracy, n_samples`；仓库内 `results/summary_by_rate.csv` 由 Notebook 写出，列名为 `cd, iou, geometric_acc, clf_acc`。两者数值口径相同，仅命名与那次运行不同。
- Notebook 最后一个单元格的自动总结文案与旧版画图纵轴设置停留在早期运行，与最终 `summary_by_rate.csv` 不一致；报告 8.8 节已说明并按实际输出重绘。以 `results/summary_by_rate.csv` 和报告表格为准。
- 主实验分类准确率来自 PyTorch 版 PointNet；`results/` 中只保留了 NumPy 版 `pointnet_model.npz`（供 OOD 检查），复跑 `--backend torch` 会在输出目录生成 `pointnet_model.pth`。
- `prepare_real_parts.py` 需要读取原工作区中其他案例的 4 个原始模型（体积数百 MB，未随仓库分发）；脱离原工作区时该脚本会因找不到源文件而报错，这是预期行为，不影响 `validate_real_parts.py` 运行。

## 许可

代码采用 MIT 许可（见 `LICENSE`）；报告与图表版权归作者所有；引用的论文版权归原作者所有。

## 参考

- Qi C R, Su H, Mo K, Guibas L J. *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation*. CVPR 2017. [arXiv:1612.00593](https://arxiv.org/abs/1612.00593)
- 其余参考文献见报告第 10 节与 `docs/论文清单.md`。
