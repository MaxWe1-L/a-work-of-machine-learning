# -*- coding: utf-8 -*-
"""
00_prepare_data.py
------------------
解析 CIFAR-10 数据并统一整理为训练/测试数据文件（.npz），同时绘制类别样例图与类别分布图。

支持两种常见数据格式（自动识别）：
  1) 官方 cifar-10-batches-py：data_batch_1..5、test_batch（pickle）
  2) fast.ai 的 cifar10 文件夹结构：train/<类别>/*.png、test/<类别>/*.png

用法：
    python 00_prepare_data.py --raw_dir /path/to/cifar10

输出：
    03_数据文件/cifar10_train.npz   x:(50000,32,32,3) uint8  y:(50000,) int64
    03_数据文件/cifar10_test.npz    x:(10000,32,32,3) uint8  y:(10000,) int64
    04_结果图/fig01_cifar10_samples.png
    04_结果图/fig02_class_distribution.png
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "03_数据文件"
FIG_DIR = ROOT / "04_结果图"

LABEL_EN = ["airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck"]
LABEL_CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]


def setup_matplotlib():
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei",
                                       "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False


def load_batch(path: Path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.uint8)
    y = np.array(d[b"labels"], dtype=np.int64)
    return x, y


def load_from_pickles(raw: Path):
    xs, ys = [], []
    for i in range(1, 6):
        x, y = load_batch(raw / f"data_batch_{i}")
        xs.append(x)
        ys.append(y)
    x_train = np.concatenate(xs, axis=0)
    y_train = np.concatenate(ys, axis=0)
    x_test, y_test = load_batch(raw / "test_batch")
    return x_train, y_train, x_test, y_test


def load_from_folders(raw: Path):
    from PIL import Image
    out = {}
    for split in ("train", "test"):
        xs, ys = [], []
        for ci, cname in enumerate(LABEL_EN):
            files = sorted((raw / split / cname).glob("*.png"))
            imgs = np.stack([np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8)
                             for f in files], axis=0)
            xs.append(imgs)
            ys.append(np.full(len(files), ci, dtype=np.int64))
        out[split] = (np.concatenate(xs, axis=0), np.concatenate(ys, axis=0))
    return out["train"][0], out["train"][1], out["test"][0], out["test"][1]


def load_from_tgz(tgz_path: Path):
    """直接从 fast.ai 的 cifar10.tgz 压缩包流式读取图片（无需先解压）。"""
    import io
    import tarfile
    from PIL import Image
    data = {"train": ([], []), "test": ([], [])}
    with tarfile.open(tgz_path, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".png"):
                continue
            parts = m.name.split("/")
            if len(parts) < 4:
                continue
            split, cname = parts[-3], parts[-2]
            if split not in data or cname not in LABEL_EN:
                continue
            f = tf.extractfile(m)
            img = np.asarray(Image.open(io.BytesIO(f.read())).convert("RGB"), dtype=np.uint8)
            data[split][0].append(img)
            data[split][1].append(LABEL_EN.index(cname))
    x_train = np.stack(data["train"][0], axis=0)
    y_train = np.array(data["train"][1], dtype=np.int64)
    x_test = np.stack(data["test"][0], axis=0)
    y_test = np.array(data["test"][1], dtype=np.int64)
    return x_train, y_train, x_test, y_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, required=True,
                        help="CIFAR-10 数据目录：cifar-10-batches-py 或 fast.ai 的 cifar10 目录")
    args = parser.parse_args()
    raw = Path(args.raw_dir)
    setup_matplotlib()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if (raw / "cifar-10-batches-py").exists():
        raw = raw / "cifar-10-batches-py"
    if raw.is_file() and (raw.name.endswith(".tgz") or raw.name.endswith(".tar.gz")):
        print("检测到 fast.ai CIFAR-10 压缩包格式：", raw)
        x_train, y_train, x_test, y_test = load_from_tgz(raw)
    elif (raw / "data_batch_1").exists():
        print("检测到官方 pickle 批次格式：", raw)
        x_train, y_train, x_test, y_test = load_from_pickles(raw)
    elif (raw / "train").exists() and (raw / "test").exists():
        print("检测到文件夹格式（train/<class>/*.png）：", raw)
        x_train, y_train, x_test, y_test = load_from_folders(raw)
    else:
        raise FileNotFoundError(f"无法识别的 CIFAR-10 目录格式：{raw}")

    assert x_train.shape == (50000, 32, 32, 3) and x_test.shape == (10000, 32, 32, 3), x_train.shape
    assert len(np.unique(y_train)) == 10 and len(np.unique(y_test)) == 10

    np.savez(DATA_DIR / "cifar10_train.npz", x=x_train, y=y_train)
    np.savez(DATA_DIR / "cifar10_test.npz", x=x_test, y=y_test)
    print("saved:", DATA_DIR / "cifar10_train.npz", x_train.shape, y_train.shape)
    print("saved:", DATA_DIR / "cifar10_test.npz", x_test.shape, y_test.shape)

    # ---------------- 图1：每类样例 ----------------
    rng = np.random.default_rng(42)
    n_show = 10
    fig, axes = plt.subplots(10, n_show, figsize=(11, 12.5))
    for c in range(10):
        idx = rng.choice(np.where(y_train == c)[0], size=n_show, replace=False)
        for j, k in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(x_train[k])
            ax.axis("off")
            if j == 0:
                ax.set_title(f"{LABEL_CN[c]}\n({LABEL_EN[c]})", fontsize=8.5, loc="left")
    fig.suptitle("CIFAR-10 训练集各类别样例（每类 10 张，32×32 像素）", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG_DIR / "fig01_cifar10_samples.png", dpi=160)
    plt.close(fig)

    # ---------------- 图2：类别分布 ----------------
    tr_cnt = np.bincount(y_train, minlength=10)
    te_cnt = np.bincount(y_test, minlength=10)
    fig, ax = plt.subplots(figsize=(9, 4))
    xx = np.arange(10)
    w = 0.38
    b1 = ax.bar(xx - w / 2, tr_cnt, width=w, label="训练集（50000）", color="#4C72B0")
    b2 = ax.bar(xx + w / 2, te_cnt, width=w, label="测试集（10000）", color="#DD8452")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 40,
                f"{int(b.get_height())}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{cn}\n{en}" for cn, en in zip(LABEL_CN, LABEL_EN)], fontsize=9)
    ax.set_ylabel("样本数")
    ax.set_ylim(0, 5800)
    ax.set_title("CIFAR-10 训练集与测试集类别分布（完全均衡）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_class_distribution.png", dpi=160)
    plt.close(fig)
    print("figures saved.")
    print("train per-class:", tr_cnt.tolist())
    print("test  per-class:", te_cnt.tolist())


if __name__ == "__main__":
    main()