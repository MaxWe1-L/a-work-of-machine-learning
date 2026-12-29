# 02_程序代码说明

## 一、运行环境

- 操作系统：Linux（x86_64），2 核 CPU、4 GB 内存即可完整运行；不需要 GPU（`03_cnn.py` 在 Apple 芯片上会自动使用 MPS，本项目最终结果在 CPU 上得到）。
- Python 3.12，依赖包及版本见 `requirements.txt`：

```
numpy 2.5.5       pandas 2.2.3      scipy 1.17.1      scikit-learn 1.10.0
scikit-image 0.26.0  matplotlib 3.11.0  seaborn 0.13.2  torch 2.16.0+cpu
torchvision 0.29.2+cpu  python-docx 1.2.0
```

安装依赖：`pip install -r requirements.txt`。

绘图中的中文使用系统字体 `Noto Sans CJK SC`（`common.py` 中依次回退到文泉驿、SimHei、Hiragino Sans GB），若系统没有中文字体会出现方框，安装任一中文字体即可。

## 二、文件清单

| 文件 | 功能 | 主要输出 |
|---|---|---|
| `common.py` | 公共模块：路径常量、npz 读取、HOG/颜色特征提取（带缓存）、指标计算、混淆矩阵绘图 | 缓存 `~/.cache/cifar_hw/feat_*.npy` |
| `00_prepare_data.py` | 读取 CIFAR-10 原始数据（官方 pickle、fast.ai 文件夹或 tgz），生成训练/测试数据文件与样例图 | `03_数据文件/cifar10_train.npz`、`cifar10_test.npz`；`fig01`、`fig02` |
| `01_classical_models.py` | 基础题主脚本：划分 45k/5k，训练逻辑回归、线性 SVM、随机森林、MLP，PCA+KMeans 无监督对比，画混淆矩阵与 MLP 训练曲线 | `classical_metrics.csv`、`report_*.csv`、`confusion_matrix_*.csv`、`mlp_training_history.csv`、`kmeans_metrics.csv`、`data_split_indices.npz`；`fig03`～`fig09` |
| `01b_learning_curve.py` | 单独计算学习曲线（4 个训练样本量 × 4 种模型），避免与 01 同进程运行时内存不足 | `learning_curve.csv`、`classical_config.json`；`fig10` |
| `02_optimize_best.py` | 基础题优化：特征方案对比、超参数网格搜索与细化、水平翻转数据增强，输出最终优化 MLP | `feature_ablation.csv`、`hyperparam_search.csv`、`optimization_summary.csv`、`optimized_mlp_*`、`optimization_config.json`；`fig11`～`fig15` |
| `03_cnn.py` | 附加题：PyTorch 小型 CNN 的四个配置（baseline / +BN / +BN+增强 / 优化）训练与消融汇总 | `cnn_*_history.csv`、`cnn_*_metrics.json`、`cnn_runs_summary.csv`；`fig16`～`fig20` |
| `04_make_report.py` | 根据 `05_结果表格` 与 `04_结果图` 生成 Word 实验报告 | `01_实验报告/CIFAR-10图像分类实验报告.docx` |

## 三、运行顺序

在 `02_程序代码` 目录下依次执行（每步都依赖前一步的产物）：

```bash
cd 02_程序代码
pip install -r requirements.txt

# 1) 整理数据（--raw_dir 指向 cifar10.tgz 或解压后的 cifar10 目录）
python 00_prepare_data.py --raw_dir /path/to/cifar10.tgz

# 2) 基础题：四类有监督模型 + 无监督对比
python 01_classical_models.py

# 3) 学习曲线（独立进程）
python 01b_learning_curve.py

# 4) 基础题优化（以 MLP 为最优模型）
python 02_optimize_best.py

# 5) 附加题 CNN：四个配置依次训练，然后汇总作图
python 03_cnn.py --mode baseline
python 03_cnn.py --mode bn
python 03_cnn.py --mode bn_aug
python 03_cnn.py --mode optimized
python 03_cnn.py --mode summarize

# 6) 生成 Word 实验报告
python 04_make_report.py
```

## 四、说明

- **随机性**：所有脚本的随机种子固定为 42；数据划分索引保存在 `05_结果表格/data_split_indices.npz`，01、02、03 共用同一份划分。
- **特征缓存**：HOG、颜色直方图、空间网格颜色的特征矩阵缓存于 `~/.cache/cifar_hw/`，首次运行自动提取（训练集约 12 s、测试集约 3 s），再次运行直接读取。
- **运行耗时参考**（2 核 CPU、4 GB 内存）：`01_classical_models.py` 约 6 min（其中随机森林 2 min、线性 SVM 1.8 min）；`01b_learning_curve.py` 约 9 min；`02_optimize_best.py` 约 14 min；`03_cnn.py` 四个配置共约 41 min（每轮 28～46 s，baseline 419 s、bn 600 s、bn_aug 547 s、optimized 877 s，summarize 约 20 s）。
- **04_make_report.py** 只读取 `05_结果表格` 中的 CSV/JSON 与 `04_结果图` 中的 PNG，不重新训练模型。