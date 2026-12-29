# -*- coding: utf-8 -*-
"""
common.py
---------
公共工具：路径定义、CIFAR-10 数据读取、HOG 与颜色特征提取（带磁盘缓存）、绘图风格。
所有脚本都通过本模块保证数据划分、类别顺序与画图风格一致。
"""
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "03_数据文件"
FIG_DIR = ROOT / "04_结果图"
TABLE_DIR = ROOT / "05_结果表格"
CACHE_DIR = Path.home() / ".cache" / "cifar_hw"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

LABEL_EN = ["airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck"]
LABEL_CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
LABEL_CN_EN = [f"{cn}({en})" for cn, en in zip(LABEL_CN, LABEL_EN)]


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei",
                                       "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 160
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    return plt


def load_cifar10():
    """读取整理好的 npz，返回 uint8 图像与 int64 标签。"""
    tr = np.load(DATA_DIR / "cifar10_train.npz")
    te = np.load(DATA_DIR / "cifar10_test.npz")
    return tr["x"], tr["y"], te["x"], te["y"]


# --------------------------------------------------------------------------
# 特征提取
# --------------------------------------------------------------------------
def _hog_one(gray: np.ndarray, orientations=9, cell=8, block=2):
    from skimage.feature import hog
    return hog(gray, orientations=orientations,
               pixels_per_cell=(cell, cell), cells_per_block=(block, block),
               block_norm="L2-Hys", feature_vector=True)


def extract_hog(x: np.ndarray) -> np.ndarray:
    """灰度 HOG 特征：32x32 图像，8x8 单元、2x2 块 -> 324 维。"""
    from skimage.color import rgb2gray
    out = []
    t0 = time.time()
    for i in range(len(x)):
        gray = rgb2gray(x[i])
        out.append(_hog_one(gray))
    feats = np.asarray(out, dtype=np.float32)
    print(f"  HOG: {feats.shape} ({time.time() - t0:.1f}s)")
    return feats


def extract_color_hist(x: np.ndarray, bins: int = 16) -> np.ndarray:
    """全局颜色直方图：RGB 三通道各 16 bin，共 48 维（按像素数归一化）。"""
    n = len(x)
    step = 256 // bins
    out = np.zeros((n, bins * 3), dtype=np.float32)
    for i in range(n):
        for c in range(3):
            q = (x[i, :, :, c].astype(np.int32) // step).ravel()
            out[i, c * bins:(c + 1) * bins] = np.bincount(q, minlength=bins) / q.size
    print(f"  颜色直方图: {out.shape}")
    return out


def extract_spatial_color(x: np.ndarray, grid: int = 4, bins: int = 8) -> np.ndarray:
    """空间网格颜色特征：4x4 网格，每格每通道 8 bin -> 4*4*3*8 = 384 维。"""
    n = len(x)
    step = 256 // bins
    cell = 32 // grid
    out = np.zeros((n, grid * grid * 3 * bins), dtype=np.float32)
    for i in range(n):
        k = 0
        for r in range(grid):
            for c in range(grid):
                patch = x[i, r * cell:(r + 1) * cell, c * cell:(c + 1) * cell, :]
                for ch in range(3):
                    q = (patch[:, :, ch].astype(np.int32) // step).ravel()
                    out[i, k:k + bins] = np.bincount(q, minlength=bins) / q.size
                    k += bins
    print(f"  空间网格颜色特征: {out.shape}")
    return out


def _cached(name: str, builder):
    path = CACHE_DIR / f"feat_{name}.npy"
    if path.exists():
        arr = np.load(path)
        print(f"  [cache] {name}: {arr.shape}")
        return arr
    arr = builder()
    np.save(path, arr)
    return arr


def get_features(x: np.ndarray, split: str, kind: str = "hog_color"):
    """按名称获取特征（带缓存）：split in {train,test}，kind in {hog,color,hog_color,spatial_color,hog_color_spatial}"""
    if kind == "hog":
        return _cached(f"{split}_hog", lambda: extract_hog(x))
    if kind == "color":
        return _cached(f"{split}_color", lambda: extract_color_hist(x))
    if kind == "spatial_color":
        return _cached(f"{split}_spatial_color", lambda: extract_spatial_color(x))
    if kind == "hog_color":
        def build():
            return np.hstack([_cached(f"{split}_hog", lambda: extract_hog(x)),
                              _cached(f"{split}_color", lambda: extract_color_hist(x))])
        return _cached(f"{split}_hog_color", build)
    if kind == "hog_color_spatial":
        def build():
            return np.hstack([_cached(f"{split}_hog", lambda: extract_hog(x)),
                              _cached(f"{split}_color", lambda: extract_color_hist(x)),
                              _cached(f"{split}_spatial_color", lambda: extract_spatial_color(x))])
        return _cached(f"{split}_hog_color_spatial", build)
    raise ValueError(kind)


# --------------------------------------------------------------------------
# 评估与画图公共函数
# --------------------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    """返回常用分类评估指标字典（准确率、宏平均/加权平均 P/R/F1）与分类报告、混淆矩阵。"""
    from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                                 classification_report, confusion_matrix)
    acc = accuracy_score(y_true, y_pred)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=LABEL_EN,
                                   output_dict=True, zero_division=0, digits=4)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    return {
        "accuracy": float(acc),
        "macro_precision": float(p_m), "macro_recall": float(r_m), "macro_f1": float(f_m),
        "weighted_precision": float(p_w), "weighted_recall": float(r_w), "weighted_f1": float(f_w),
        "report": report, "confusion_matrix": cm,
    }


def plot_confusion_matrix(cm, save_path, title, normalize=True):
    """画混淆矩阵热力图（按真实类别归一化为百分比，格内标注百分比）。"""
    plt = setup_matplotlib()
    cm = np.asarray(cm)
    if normalize:
        row_sum = cm.sum(axis=1, keepdims=True).clip(min=1)
        mat = cm / row_sum * 100.0
        fmt = lambda v: f"{v:.1f}" if v >= 6 else (f"{v:.0f}" if v > 0.5 else "")
        cbar_label = "占该真实类别的比例 (%)"
    else:
        mat = cm.astype(float)
        fmt = lambda v: f"{int(v)}" if v > 0 else ""
        cbar_label = "样本数"
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=100 if normalize else None)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(LABEL_CN, fontsize=9)
    ax.set_yticklabels(LABEL_CN, fontsize=9)
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.set_title(title, fontsize=12)
    for i in range(10):
        for j in range(10):
            v = mat[i, j]
            if v > 0.5:
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=7.5,
                        color="white" if v > 55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=cbar_label)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)