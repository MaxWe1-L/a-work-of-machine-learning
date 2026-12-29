# -*- coding: utf-8 -*-
"""
03_cnn.py
---------
附加题（20 分）：基于深度学习的 CIFAR-10 图像分类。

在相同的数据划分（45000 训练 / 5000 验证 / 10000 测试）上完成：
  1) baseline  ：3 个卷积块 + 2 层全连接的小型 CNN（无 BN、无 Dropout、无数据增强）
  2) bn        ：在卷积后加入 BatchNorm
  3) bn_aug    ：BatchNorm + 数据增强（4 像素填充随机裁剪 + 随机水平翻转）
  4) optimized ：BatchNorm + 数据增强 + Dropout + 权重衰减 + 余弦退火 + 标签平滑

用法（在 02_程序代码 目录下运行）：
    python 03_cnn.py --mode baseline
    python 03_cnn.py --mode bn
    python 03_cnn.py --mode bn_aug
    python 03_cnn.py --mode optimized
    python 03_cnn.py --mode summarize     # 汇总对比图、消融图、混淆矩阵、错例图、结构示意图
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.v2.functional as TF

import common

SEED = 42
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
BATCH = 128

CONFIGS = {
    "baseline": dict(use_bn=False, dropout=0.0, augment=False, epochs=15, lr=1e-3,
                     weight_decay=0.0, cosine=False, label_smoothing=0.0),
    "bn": dict(use_bn=True, dropout=0.0, augment=False, epochs=15, lr=1e-3,
               weight_decay=0.0, cosine=False, label_smoothing=0.0),
    "bn_aug": dict(use_bn=True, dropout=0.0, augment=True, epochs=15, lr=1e-3,
                   weight_decay=0.0, cosine=False, label_smoothing=0.0),
    "optimized": dict(use_bn=True, dropout=0.3, augment=True, epochs=25, lr=1e-3,
                      weight_decay=5e-4, cosine=True, label_smoothing=0.1),
}
NAMES_CN = {"baseline": "基线 CNN", "bn": "+BatchNorm",
            "bn_aug": "+BatchNorm+数据增强", "optimized": "优化后 CNN"}
COLORS = {"baseline": "#4C72B0", "bn": "#DD8452", "bn_aug": "#55A868", "optimized": "#C44E52"}


class CIFAR10Dataset(Dataset):
    """直接基于 uint8 ndarray 的轻量数据集；数据增强只作用于训练集。"""

    def __init__(self, x_np, y_np, augment=False):
        self.x = torch.from_numpy(np.ascontiguousarray(x_np)).permute(0, 3, 1, 2).contiguous()  # uint8
        self.y = torch.from_numpy(np.asarray(y_np)).long()
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i].to(torch.float32).div(255.0)
        if self.augment:
            img = TF.pad(img, [4, 4, 4, 4], padding_mode="reflect")
            top = int(torch.randint(0, 9, (1,)).item())
            left = int(torch.randint(0, 9, (1,)).item())
            img = TF.crop(img, top, left, 32, 32)
            if torch.rand(1).item() < 0.5:
                img = TF.horizontal_flip(img)
        img = (img - MEAN) / STD
        return img, self.y[i]


class SmallCNN(nn.Module):
    """3 个卷积块（Conv3x3 - [BN] - ReLU - MaxPool）+ 2 层全连接的小型 CNN。"""

    def __init__(self, use_bn=False, dropout=0.0):
        super().__init__()

        def block(cin, cout):
            layers = [nn.Conv2d(cin, cout, kernel_size=3, padding=1)]
            if use_bn:
                layers.append(nn.BatchNorm2d(cout))
            layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            return layers

        self.features = nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate(model, loader, criterion, device, return_probs=False):
    model.eval()
    tot_loss, correct, n = 0.0, 0, 0
    ys, ps, prob_list = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            tot_loss += loss.item() * len(yb)
            pred = out.argmax(1)
            correct += (pred == yb).sum().item()
            n += len(yb)
            ys.append(yb.cpu().numpy())
            ps.append(pred.cpu().numpy())
            if return_probs:
                prob_list.append(torch.softmax(out, dim=1).cpu().numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    probs = np.concatenate(prob_list) if return_probs else None
    return tot_loss / n, correct / n, y_true, y_pred, probs


def run_mode(mode):
    cfg = CONFIGS[mode]
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"===== {mode} | device={device} | cfg={cfg}", flush=True)

    x, y, xt, yt = common.load_cifar10()
    idx = np.load(common.TABLE_DIR / "data_split_indices.npz")
    tr_idx, val_idx = idx["train_idx"], idx["val_idx"]

    train_set = CIFAR10Dataset(x[tr_idx], y[tr_idx], augment=cfg["augment"])
    val_set = CIFAR10Dataset(x[val_idx], y[val_idx], augment=False)
    test_set = CIFAR10Dataset(xt, yt, augment=False)

    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=2,
                              persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2)

    model = SmallCNN(use_bn=cfg["use_bn"], dropout=cfg["dropout"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion_train = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    criterion_eval = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
                 if cfg["cosine"] else None)

    hist = []
    best_val, best_epoch, best_state = -1.0, 0, None
    t0 = time.time()
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        te = time.time()
        tr_loss, tr_correct, tr_n = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion_train(out, yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(yb)
            tr_correct += (out.argmax(1) == yb).sum().item()
            tr_n += len(yb)
        if device.type == "mps":
            torch.mps.synchronize()
        cur_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        tr_loss /= tr_n
        tr_acc = tr_correct / tr_n
        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion_eval, device)
        hist.append({"epoch": ep, "lr": cur_lr, "train_loss": tr_loss, "train_acc": tr_acc,
                     "val_loss": val_loss, "val_acc": val_acc, "time_s": round(time.time() - te, 2)})
        if val_acc > best_val + 1e-6:
            best_val, best_epoch = val_acc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  epoch {ep:2d}/{cfg['epochs']} lr={cur_lr:.2e} train_loss={tr_loss:.4f} "
              f"train_acc={tr_acc * 100:.2f}% val_loss={val_loss:.4f} val_acc={val_acc * 100:.2f}% "
              f"({hist[-1]['time_s']}s)", flush=True)

    train_time = time.time() - t0
    model.load_state_dict(best_state)
    test_loss, test_acc, y_true, y_pred, probs = evaluate(
        model, test_loader, criterion_eval, device, return_probs=True)
    m = common.compute_metrics(y_true, y_pred)
    print(f"[{mode}] best_epoch={best_epoch} val_acc={best_val:.4f} test_acc={test_acc:.4f} "
          f"macro_f1={m['macro_f1']:.4f} train_time={train_time:.1f}s", flush=True)

    pd.DataFrame(hist).to_csv(common.TABLE_DIR / f"cnn_{mode}_history.csv", index=False,
                              encoding="utf-8-sig")
    pd.DataFrame(m["report"]).T.to_csv(common.TABLE_DIR / f"cnn_{mode}_report.csv",
                                       encoding="utf-8-sig")
    pd.DataFrame(m["confusion_matrix"], index=common.LABEL_EN, columns=common.LABEL_EN).to_csv(
        common.TABLE_DIR / f"cnn_{mode}_confusion.csv", encoding="utf-8-sig")
    np.savez(common.TABLE_DIR / f"cnn_{mode}_preds.npz", y_true=y_true, y_pred=y_pred, probs=probs)
    summary = {"mode": mode, "name_cn": NAMES_CN[mode], "epochs": cfg["epochs"],
               "best_epoch": int(best_epoch), "best_val_acc": round(float(best_val), 4),
               "test_loss": round(float(test_loss), 4), "test_acc": round(float(test_acc), 4),
               "macro_precision": round(m["macro_precision"], 4),
               "macro_recall": round(m["macro_recall"], 4),
               "macro_f1": round(m["macro_f1"], 4), "weighted_f1": round(m["weighted_f1"], 4),
               "n_params": int(n_params), "train_time_s": round(train_time, 1)}
    with open(common.TABLE_DIR / f"cnn_{mode}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("saved:", common.TABLE_DIR / f"cnn_{mode}_metrics.json")


# --------------------------------------------------------------------------
# 汇总：对比图、消融图、混淆矩阵、错例图、结构示意图
# --------------------------------------------------------------------------
def summarize():
    plt = common.setup_matplotlib()
    modes = ["baseline", "bn", "bn_aug", "optimized"]
    rows, hists = [], {}
    for mode in modes:
        with open(common.TABLE_DIR / f"cnn_{mode}_metrics.json", "r", encoding="utf-8") as f:
            rows.append(json.load(f))
        hists[mode] = pd.read_csv(common.TABLE_DIR / f"cnn_{mode}_history.csv")
    df = pd.DataFrame(rows)[["mode", "name_cn", "epochs", "best_epoch", "best_val_acc",
                             "test_acc", "macro_precision", "macro_recall", "macro_f1",
                             "n_params", "train_time_s"]]
    df.to_csv(common.TABLE_DIR / "cnn_runs_summary.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))

    # ---- 图17：训练过程曲线（4 个配置对比）----
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    panels = [("train_loss", "训练损失"), ("val_loss", "验证损失"),
              ("train_acc", "训练准确率"), ("val_acc", "验证准确率")]
    for ax, (col, title) in zip(axes.flat, panels):
        for mode in modes:
            ax.plot(hists[mode]["epoch"], hists[mode][col], "o-", ms=2.5, lw=1.4,
                    label=NAMES_CN[mode], color=COLORS[mode])
        ax.set_xlabel("训练轮次（epoch）")
        ax.set_ylabel(title + ("（%）" if "acc" in col else ""))
        if "acc" in col:
            ax.set_ylim(0.2, 1.0)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}"))
        ax.set_title(f"CNN {title}变化曲线")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(common.FIG_DIR / "fig17_cnn_training_curves.png")
    plt.close(fig)

    # ---- 图18：消融实验柱状图 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    xx = np.arange(len(modes))
    w = 0.36
    b1 = ax.bar(xx - w / 2, df["test_acc"] * 100, w, label="测试准确率", color="#4C72B0")
    b2 = ax.bar(xx + w / 2, df["macro_f1"] * 100, w, label="宏平均 F1", color="#DD8452")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5,
                f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{NAMES_CN[m]}\n({CONFIGS[m]['epochs']}轮)" for m in modes], fontsize=9)
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 100)
    ax.set_title("CNN 优化消融实验（测试集 10000 张）")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(common.FIG_DIR / "fig18_cnn_ablation.png")
    plt.close(fig)

    # ---- 图19：优化后 CNN 混淆矩阵 ----
    cm = pd.read_csv(common.TABLE_DIR / "cnn_optimized_confusion.csv", index_col=0).values
    opt_acc = float(df.loc[df["mode"] == "optimized", "test_acc"].iloc[0])
    common.plot_confusion_matrix(
        cm, common.FIG_DIR / "fig19_cnn_confusion_optimized.png",
        f"优化后 CNN 测试集混淆矩阵（准确率 {opt_acc * 100:.2f}%）")

    # ---- 图20：错例展示（优化后 CNN）----
    zd = np.load(common.TABLE_DIR / "cnn_optimized_preds.npz")
    yt, yp, probs = zd["y_true"], zd["y_pred"], zd["probs"]
    x, y, xt, ytest = common.load_cifar10()
    wrong = np.where(yt != yp)[0]
    rng = np.random.default_rng(SEED)
    sel = rng.choice(wrong, size=20, replace=False)
    conf = probs[sel, yp[sel]]
    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    for ax, k, c in zip(axes.flat, sel, conf):
        ax.imshow(xt[k])
        ax.set_title(f"真实:{common.LABEL_CN[yt[k]]} 预测:{common.LABEL_CN[yp[k]]}\n置信度 {c * 100:.1f}%",
                     fontsize=8.5)
        ax.axis("off")
    fig.suptitle(f"优化后 CNN 的部分错例（测试集错误样本共 {len(wrong)} 张）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(common.FIG_DIR / "fig20_cnn_misclassified.png")
    plt.close(fig)

    # ---- 图16：网络结构示意图 ----
    draw_architecture(plt)


def draw_architecture(plt):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(14, 4.2))
    ax.set_xlim(0, 14.45); ax.set_ylim(0, 4.2); ax.axis("off")
    boxes = [
        ("输入\n32×32×3", "#D9E2F3"),
        ("Conv 3×3\n32 + BN + ReLU", "#BBD0EA"),
        ("MaxPool\n2×2 → 16×16", "#E7EEF8"),
        ("Conv 3×3\n64 + BN + ReLU", "#BBD0EA"),
        ("MaxPool\n2×2 → 8×8", "#E7EEF8"),
        ("Conv 3×3\n128 + BN + ReLU", "#BBD0EA"),
        ("MaxPool\n2×2 → 4×4", "#E7EEF8"),
        ("Flatten\n128×4×4=2048", "#FBE2D5"),
        ("FC 256\nReLU + Dropout(0.3)", "#F6D4C2"),
        ("FC 10\nSoftmax 输出", "#F6D4C2"),
    ]
    n = len(boxes)
    bw, bh, gap = 1.12, 1.05, 0.3
    x0 = 0.25
    for i, (txt, color) in enumerate(boxes):
        x = x0 + i * (bw + gap)
        box = FancyBboxPatch((x, 1.5), bw, bh, boxstyle="round,pad=0.03,rounding_size=0.08",
                             linewidth=1.1, edgecolor="#4D5B73", facecolor=color)
        ax.add_patch(box)
        ax.text(x + bw / 2, 1.5 + bh / 2, txt, ha="center", va="center", fontsize=7.8)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + bw, 1.5 + bh / 2), (x + bw + gap, 1.5 + bh / 2),
                                         arrowstyle="-|>", mutation_scale=9, color="#4D5B73"))
    ax.text(7.2, 3.65, "优化后 CNN（SmallCNN + BatchNorm + Dropout）结构示意", ha="center",
            fontsize=13)
    ax.text(7.2, 0.85,
            "基线 CNN 与优化后 CNN 的卷积通道相同（32→64→128），区别在于：基线没有 BN / Dropout / 数据增强，"
            "优化后加入 BN、Dropout(0.3)、随机裁剪+水平翻转、权重衰减 5e-4、余弦退火学习率与标签平滑 0.1",
            ha="center", fontsize=9, color="#333333")
    fig.tight_layout()
    fig.savefig(common.FIG_DIR / "fig16_cnn_architecture.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True,
                        choices=["baseline", "bn", "bn_aug", "optimized", "summarize"])
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize()
    else:
        run_mode(args.mode)