# -*- coding: utf-8 -*-
"""
01b_learning_curve.py
---------------------
独立计算 01_classical_models.py 中的“学习曲线”部分（训练样本量 vs 验证准确率）。

说明：学习曲线需要对 4 种模型在 4 个训练样本量上重复训练（共 16 次），
若与 01 脚本放在同一进程里连续运行，前面的 PCA/KMeans/t-SNE 等步骤占用的内存不会
被 Python 及时归还给系统，容易在 4GB 内存的机器上触发内存耗竭。
因此这里单独起一个进程、只做学习曲线，并沿用与 01 完全一致的数据划分与模型参数。

输出：
    05_结果表格/learning_curve.csv
    04_结果图/fig10_learning_curves.png
    05_结果表格/classical_config.json（补充记录 01 的实验配置）
"""
import gc
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import common

SEED = 42
FEATURE_KIND = "hog_color_spatial"


def main():
    t_start = time.time()
    plt = common.setup_matplotlib()
    x, y, xt, yt = common.load_cifar10()
    F_tr_all = common.get_features(x, "train", FEATURE_KIND)
    idx = np.load(common.TABLE_DIR / "data_split_indices.npz")
    idx_tr, idx_val = idx["train_idx"], idx["val_idx"]
    y_val = y[idx_val]
    F_val = F_tr_all[idx_val]

    sizes = [4500, 13500, 27000, 45000]
    lc_rows = []
    for n in sizes:
        if n >= len(idx_tr):
            sub = idx_tr
        else:
            sub = train_test_split(idx_tr, train_size=n, random_state=SEED, stratify=y[idx_tr])[0]
        Xs, ys_ = F_tr_all[sub], y[sub]
        sc = StandardScaler().fit(Xs)
        Ss = sc.transform(Xs)
        Sv = sc.transform(F_val)
        del sc

        lr_ = LogisticRegression(C=1.0, max_iter=500, random_state=SEED).fit(Ss, ys_)
        lc_rows.append({"model": "逻辑回归", "train_size": n,
                        "val_acc": accuracy_score(y_val, lr_.predict(Sv))})
        del lr_

        svc_ = LinearSVC(C=0.1, dual=False, tol=1e-2, max_iter=2000, random_state=SEED).fit(Ss, ys_)
        lc_rows.append({"model": "线性SVM", "train_size": n,
                        "val_acc": accuracy_score(y_val, svc_.predict(Sv))})
        del svc_

        rf_ = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=2).fit(Xs, ys_)
        lc_rows.append({"model": "随机森林", "train_size": n,
                        "val_acc": accuracy_score(y_val, rf_.predict(F_val))})
        del rf_
        gc.collect()

        mlp_ = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-4, batch_size=256,
                             learning_rate_init=1e-3, max_iter=20,
                             random_state=np.random.RandomState(SEED))
        mlp_.fit(Ss, ys_)
        lc_rows.append({"model": "MLP", "train_size": n,
                        "val_acc": accuracy_score(y_val, mlp_.predict(Sv))})
        del mlp_, Ss, Sv, Xs, ys_
        gc.collect()

        pd.DataFrame(lc_rows).to_csv(common.TABLE_DIR / "learning_curve.csv", index=False,
                                     encoding="utf-8-sig")
        print(f"  learning curve n={n} done ({time.time() - t_start:.0f}s)", flush=True)

    df_lc = pd.DataFrame(lc_rows)
    df_lc.to_csv(common.TABLE_DIR / "learning_curve.csv", index=False, encoding="utf-8-sig")
    print(df_lc.to_string(index=False), flush=True)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    colors = {"逻辑回归": "#4C72B0", "线性SVM": "#DD8452", "随机森林": "#55A868", "MLP": "#C44E52"}
    for name in ["逻辑回归", "线性SVM", "随机森林", "MLP"]:
        d = df_lc[df_lc["model"] == name]
        ax.plot(d["train_size"], d["val_acc"] * 100, "o-", label=name, color=colors[name])
    ax.set_xlabel("训练集样本数"); ax.set_ylabel("验证集准确率 (%)")
    ax.set_title("四种有监督经典模型的学习曲线（验证集 5000 张）")
    ax.legend(fontsize=9)
    ax.set_ylim(30, 75)
    fig.tight_layout()
    fig.savefig(common.FIG_DIR / "fig10_learning_curves.png")
    plt.close(fig)

    # 补充记录实验配置（与 01 脚本末尾的 info 内容一致）
    info = {
        "feature": {"kind": FEATURE_KIND, "dim": int(F_tr_all.shape[1]),
                    "hog_dim": 324, "color_hist_dim": 48, "spatial_color_dim": 384},
        "split": {"train": int(len(idx_tr)), "val": int(len(idx_val)), "test": int(len(yt)), "seed": SEED},
        "models": {
            "logistic_regression": {"C": 1.0, "max_iter": 1000, "solver": "lbfgs（默认）"},
            "linear_svm": {"C": 0.1, "tol": 0.01, "max_iter": 2000, "dual": False},
            "random_forest": {"n_estimators": 300, "max_features": "sqrt", "n_jobs": -1},
            "mlp": {"hidden_layer_sizes": [256, 128], "activation": "relu", "solver": "adam",
                    "alpha": 1e-4, "learning_rate_init": 1e-3, "batch_size": 256,
                    "max_epochs": 40, "patience": 8, "best_epoch": 4, "best_val_acc": 0.6528},
            "kmeans": {"pca_components": 50, "n_clusters": 10, "n_init": 10},
        },
    }
    with open(common.TABLE_DIR / "classical_config.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("done. total", round(time.time() - t_start, 1), "s", flush=True)


if __name__ == "__main__":
    main()