# -*- coding: utf-8 -*-
"""
01_classical_models.py
----------------------
基础题（80 分）：
在 CIFAR-10 上比较 4 种有监督经典机器学习方法（逻辑回归、线性 SVM、随机森林、MLP）
与 1 种无监督方法（PCA + KMeans 聚类）的分类/聚类效果。

数据划分：官方训练集 50000 张中分层划分 45000 训练 / 5000 验证，
官方测试集 10000 张只用于最终评估。
特征：灰度 HOG（324 维）+ 全局颜色直方图（48 维）+ 4×4 空间网格颜色特征（384 维）= 756 维。

输出：05_结果表格/*.csv、04_结果图/fig03~fig10*.png
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix,
                             log_loss, normalized_mutual_info_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import common

warnings.filterwarnings("ignore")
plt = common.setup_matplotlib()

SEED = 42
N_VAL = 5000
FEATURE_KIND = "hog_color_spatial"
CM_FIG_NUM = {"logistic_regression": "fig04", "linear_svm": "fig05",
              "random_forest": "fig06", "mlp": "fig07"}


# --------------------------------------------------------------------------
# MLP 逐 epoch 训练（partial_fit，Adam 状态连续），带验证集早停
# --------------------------------------------------------------------------
def train_mlp(S_tr, y_tr, S_val, y_val,
              hidden=(256, 128), alpha=1e-4, lr=1e-3, batch=256,
              max_epochs=40, patience=8, seed=SEED):
    mlp = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                        alpha=alpha, batch_size=batch, learning_rate_init=lr,
                        max_iter=1, random_state=np.random.RandomState(seed))
    hist = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_epoch, bad = -1.0, 0, 0
    best_w = None
    for ep in range(1, max_epochs + 1):
        mlp.partial_fit(S_tr, y_tr, classes=np.arange(10))
        tr_pred = mlp.predict(S_tr)
        val_prob = mlp.predict_proba(S_val)
        val_pred = val_prob.argmax(axis=1)
        hist["epoch"].append(ep)
        hist["train_loss"].append(float(mlp.loss_))
        hist["train_acc"].append(float(accuracy_score(y_tr, tr_pred)))
        hist["val_loss"].append(float(log_loss(y_val, val_prob, labels=np.arange(10))))
        hist["val_acc"].append(float(accuracy_score(y_val, val_pred)))
        if hist["val_acc"][-1] > best_val + 1e-6:
            best_val = hist["val_acc"][-1]
            best_epoch = ep
            bad = 0
            best_w = ([c.copy() for c in mlp.coefs_], [i.copy() for i in mlp.intercepts_])
        else:
            bad += 1
            if bad >= patience:
                break
    mlp.coefs_, mlp.intercepts_ = best_w
    return mlp, pd.DataFrame(hist), best_epoch, best_val


def save_model_outputs(key, name_cn, y_test, y_pred, train_time, test_time, metrics_rows):
    """汇总保存单个模型的指标、分类报告、混淆矩阵（csv）与混淆矩阵图。"""
    m = common.compute_metrics(y_test, y_pred)
    row = {"model_key": key, "model": name_cn, "accuracy": m["accuracy"],
           "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
           "macro_f1": m["macro_f1"], "weighted_precision": m["weighted_precision"],
           "weighted_recall": m["weighted_recall"], "weighted_f1": m["weighted_f1"],
           "train_time_s": round(train_time, 3), "test_time_s": round(test_time, 4)}
    metrics_rows.append(row)
    rep = pd.DataFrame(m["report"]).T
    rep.to_csv(common.TABLE_DIR / f"report_{key}.csv", encoding="utf-8-sig")
    cm = m["confusion_matrix"]
    pd.DataFrame(cm, index=common.LABEL_EN, columns=common.LABEL_EN).to_csv(
        common.TABLE_DIR / f"confusion_matrix_{key}.csv", encoding="utf-8-sig")
    common.plot_confusion_matrix(
        cm, common.FIG_DIR / f"{CM_FIG_NUM[key]}_confusion_{key}.png",
        f"{name_cn} 测试集混淆矩阵（准确率 {m['accuracy'] * 100:.2f}%）")
    print(f"[{name_cn}] acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
          f"train={train_time:.1f}s", flush=True)
    return m


def main():
    t_start = time.time()
    x, y, xt, yt = common.load_cifar10()
    print("加载特征 ...", flush=True)
    F_tr_all = common.get_features(x, "train", FEATURE_KIND)   # (50000, 756)
    F_te = common.get_features(xt, "test", FEATURE_KIND)       # (10000, 756)

    # ---------------- 数据划分 ----------------
    idx = np.arange(len(y))
    idx_tr, idx_val = train_test_split(idx, test_size=N_VAL, random_state=SEED, stratify=y)
    np.savez(common.TABLE_DIR / "data_split_indices.npz",
             train_idx=idx_tr, val_idx=idx_val,
             test_idx=np.arange(len(yt)))
    X_tr, y_tr = F_tr_all[idx_tr], y[idx_tr]
    X_val, y_val = F_tr_all[idx_val], y[idx_val]
    print(f"train={X_tr.shape} val={X_val.shape} test={F_te.shape}", flush=True)

    scaler = StandardScaler().fit(X_tr)
    S_tr, S_val, S_te = scaler.transform(X_tr), scaler.transform(X_val), scaler.transform(F_te)

    metrics_rows = []
    preds = {"y_test": yt}

    # ---------------- 1. 逻辑回归 ----------------
    t0 = time.time()
    lr_model = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    lr_model.fit(S_tr, y_tr)
    t_lr = time.time() - t0
    t0 = time.time()
    pred_lr = lr_model.predict(S_te)
    t_lr_test = time.time() - t0
    preds["logistic_regression"] = pred_lr
    save_model_outputs("logistic_regression", "逻辑回归（Logistic Regression）",
                       yt, pred_lr, t_lr, t_lr_test, metrics_rows)

    # ---------------- 2. 线性支持向量机 ----------------
    t0 = time.time()
    svm_model = LinearSVC(C=0.1, dual=False, tol=1e-2, max_iter=2000, random_state=SEED)
    svm_model.fit(S_tr, y_tr)
    t_svm = time.time() - t0
    t0 = time.time()
    pred_svm = svm_model.predict(S_te)
    t_svm_test = time.time() - t0
    preds["linear_svm"] = pred_svm
    save_model_outputs("linear_svm", "线性支持向量机（Linear SVM）",
                       yt, pred_svm, t_svm, t_svm_test, metrics_rows)

    # ---------------- 3. 随机森林 ----------------
    t0 = time.time()
    rf_model = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    rf_model.fit(X_tr, y_tr)
    t_rf = time.time() - t0
    t0 = time.time()
    pred_rf = rf_model.predict(F_te)
    t_rf_test = time.time() - t0
    preds["random_forest"] = pred_rf
    save_model_outputs("random_forest", "随机森林（Random Forest）",
                       yt, pred_rf, t_rf, t_rf_test, metrics_rows)

    # ---------------- 4. MLP（逐 epoch + 验证集早停） ----------------
    t0 = time.time()
    mlp_model, mlp_hist, mlp_best_epoch, mlp_best_val = train_mlp(
        S_tr, y_tr, S_val, y_val, hidden=(256, 128), alpha=1e-4, lr=1e-3,
        batch=256, max_epochs=40, patience=8)
    t_mlp = time.time() - t0
    t0 = time.time()
    pred_mlp = mlp_model.predict(S_te)
    t_mlp_test = time.time() - t0
    preds["mlp"] = pred_mlp
    mlp_hist.to_csv(common.TABLE_DIR / "mlp_training_history.csv", index=False,
                    encoding="utf-8-sig")
    mlp_metrics = save_model_outputs(
        "mlp", "多层感知机（MLP）", yt, pred_mlp, t_mlp, t_mlp_test, metrics_rows)
    print(f"MLP 早停于 epoch {len(mlp_hist)}，最优 epoch={mlp_best_epoch}，"
          f"val_acc={mlp_best_val:.4f}", flush=True)

    # ---------------- 保存预测与指标表 ----------------
    np.savez(common.TABLE_DIR / "classical_predictions.npz", **preds)
    df_metrics = pd.DataFrame(metrics_rows)
    df_metrics.to_csv(common.TABLE_DIR / "classical_metrics.csv", index=False,
                      encoding="utf-8-sig")
    print(df_metrics[["model", "accuracy", "macro_f1", "train_time_s"]].to_string(index=False),
          flush=True)

    # ---------------- MLP 训练过程曲线 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.plot(mlp_hist["epoch"], mlp_hist["train_loss"], "o-", ms=3, label="训练损失（交叉熵）", color="#4C72B0")
    ax.plot(mlp_hist["epoch"], mlp_hist["val_loss"], "s-", ms=3, label="验证损失（交叉熵）", color="#DD8452")
    ax.set_yscale("log")
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10])
    ax.set_yticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlabel("训练轮次（epoch）"); ax.set_ylabel("损失（对数坐标）")
    ax.set_title("MLP 训练/验证损失变化曲线")
    ax.axvline(mlp_best_epoch, ls="--", color="gray", lw=1)
    ax.annotate(f"最优 epoch={mlp_best_epoch}", xy=(mlp_best_epoch, 0.3),
                xytext=(mlp_best_epoch + 1.2, 0.25), fontsize=8, color="gray")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(mlp_hist["epoch"], mlp_hist["train_acc"], "o-", ms=3, label="训练准确率", color="#4C72B0")
    ax.plot(mlp_hist["epoch"], mlp_hist["val_acc"], "s-", ms=3, label="验证准确率", color="#DD8452")
    ax.axvline(mlp_best_epoch, ls="--", color="gray", lw=1)
    ax.annotate(f"最优 epoch={mlp_best_epoch}，val={mlp_best_val * 100:.2f}%",
                xy=(mlp_best_epoch, mlp_best_val),
                xytext=(mlp_best_epoch + 2.0, 0.70), fontsize=8,
                color="gray", arrowprops=dict(arrowstyle="->", color="gray"))
    ax.set_xlabel("训练轮次（epoch）"); ax.set_ylabel("准确率")
    ax.set_title("MLP 训练/验证准确率变化曲线")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(common.FIG_DIR / "fig08_mlp_training_curve.png")
    plt.close(fig)

    # ---------------- 5. 无监督：PCA(50) + KMeans ----------------
    pca = PCA(n_components=50, random_state=SEED).fit(S_tr)
    P_tr, P_te = pca.transform(S_tr), pca.transform(S_te)
    evr = float(pca.explained_variance_ratio_.sum())
    km = KMeans(n_clusters=10, n_init=10, random_state=SEED).fit(P_tr)
    cl = km.predict(P_te)

    ari = float(adjusted_rand_score(yt, cl))
    nmi = float(normalized_mutual_info_score(yt, cl))
    cm_km = confusion_matrix(yt, cl, labels=list(range(10)))
    r_ind, c_ind = linear_sum_assignment(-cm_km)
    acc_km = float(cm_km[r_ind, c_ind].sum() / len(yt))
    purity = float(cm_km.max(axis=0).sum() / len(yt))
    sil = float(silhouette_score(P_te, cl, sample_size=3000, random_state=SEED))
    km_row = {"method": "PCA(50)+KMeans", "pca_components": 50, "pca_explained_var": round(evr, 4),
              "n_clusters": 10, "ari": round(ari, 4), "nmi": round(nmi, 4),
              "clustering_acc": round(acc_km, 4), "purity": round(purity, 4),
              "silhouette": round(sil, 4)}
    pd.DataFrame([km_row]).to_csv(common.TABLE_DIR / "kmeans_metrics.csv", index=False,
                                  encoding="utf-8-sig")
    pd.DataFrame(cm_km, index=common.LABEL_EN,
                 columns=[f"cluster_{i}" for i in range(10)]).to_csv(
        common.TABLE_DIR / "kmeans_contingency.csv", encoding="utf-8-sig")
    print("KMeans:", km_row, flush=True)

    # KMeans t-SNE 可视化（测试集分层抽样 3000 张）
    rng = np.random.default_rng(SEED)
    sel = np.concatenate([rng.choice(np.where(yt == c)[0], size=300, replace=False)
                          for c in range(10)])
    emb = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=30,
               random_state=SEED).fit_transform(P_te[sel])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    cmap = plt.get_cmap("tab10")
    ax = axes[0]
    for c in range(10):
        m = yt[sel] == c
        ax.scatter(emb[m, 0], emb[m, 1], s=6, color=cmap(c), alpha=0.75, label=common.LABEL_CN[c])
    ax.set_title("按真实类别着色（t-SNE 降维到 2 维）")
    ax.legend(fontsize=7, markerscale=1.6, ncol=2, loc="best")
    ax.set_xticks([]); ax.set_yticks([])
    ax = axes[1]
    for k in range(10):
        m = cl[sel] == k
        ax.scatter(emb[m, 0], emb[m, 1], s=6, color=cmap(k), alpha=0.75, label=f"簇{k}")
    ax.set_title("按 KMeans 聚类结果着色（PCA 50 维输入）")
    ax.legend(fontsize=7, markerscale=1.6, ncol=2, loc="best")
    ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"KMeans 聚类可视化对比（ACC={acc_km * 100:.1f}%，ARI={ari:.3f}，NMI={nmi:.3f}）",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(common.FIG_DIR / "fig09_kmeans_tsne.png")
    plt.close(fig)
    print("fig09 done", flush=True)

    # ---------------- 图3：模型对比柱状图 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4),
                             gridspec_kw={"width_ratios": [2.1, 1]})
    names = ["逻辑回归", "线性SVM", "随机森林", "MLP"]
    accs = df_metrics["accuracy"].values * 100
    f1s = df_metrics["macro_f1"].values * 100
    xx = np.arange(4)
    w = 0.36
    b1 = axes[0].bar(xx - w / 2, accs, w, label="准确率 Accuracy", color="#4C72B0")
    b2 = axes[0].bar(xx + w / 2, f1s, w, label="宏平均 F1", color="#DD8452")
    for b in list(b1) + list(b2):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8,
                     f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(xx); axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 80); axes[0].set_ylabel("百分比 (%)")
    axes[0].set_title("有监督经典模型测试集表现对比")
    axes[0].legend(fontsize=8, loc="upper left")

    km_names = ["聚类ACC", "纯度 Purity", "ARI", "NMI"]
    km_vals = [acc_km * 100, purity * 100, ari * 100, nmi * 100]
    b = axes[1].bar(np.arange(4), km_vals, color="#55A868")
    for bb in b:
        axes[1].text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.8,
                     f"{bb.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(np.arange(4)); axes[1].set_xticklabels(km_names, fontsize=8)
    axes[1].set_ylim(0, max(100, max(km_vals) + 15))
    axes[1].set_title("无监督 KMeans（PCA 50维）")
    fig.tight_layout()
    fig.savefig(common.FIG_DIR / "fig03_model_comparison.png")
    plt.close(fig)
    print("fig03 done", flush=True)

    # ---------------- 图10：学习曲线（训练样本量 vs 验证准确率） ----------------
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
        Sv = sc.transform(X_val)

        lr_ = LogisticRegression(C=1.0, max_iter=500, random_state=SEED).fit(Ss, ys_)
        lc_rows.append({"model": "逻辑回归", "train_size": n,
                        "val_acc": accuracy_score(y_val, lr_.predict(Sv))})

        svc_ = LinearSVC(C=0.1, dual=False, tol=1e-2, max_iter=2000, random_state=SEED).fit(Ss, ys_)
        lc_rows.append({"model": "线性SVM", "train_size": n,
                        "val_acc": accuracy_score(y_val, svc_.predict(Sv))})

        rf_ = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Xs, ys_)
        lc_rows.append({"model": "随机森林", "train_size": n,
                        "val_acc": accuracy_score(y_val, rf_.predict(X_val))})

        mlp_ = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-4, batch_size=256,
                             learning_rate_init=1e-3, max_iter=20,
                             random_state=np.random.RandomState(SEED))
        mlp_.fit(Ss, ys_)
        lc_rows.append({"model": "MLP", "train_size": n,
                        "val_acc": accuracy_score(y_val, mlp_.predict(Sv))})
        print(f"  learning curve n={n} done ({time.time() - t_start:.0f}s)", flush=True)

    df_lc = pd.DataFrame(lc_rows)
    df_lc.to_csv(common.TABLE_DIR / "learning_curve.csv", index=False, encoding="utf-8-sig")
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

    # ---------------- 记录实验配置 ----------------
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
                    "max_epochs": 40, "patience": 8, "best_epoch": int(mlp_best_epoch),
                    "best_val_acc": round(float(mlp_best_val), 4)},
            "kmeans": {"pca_components": 50, "n_clusters": 10, "n_init": 10},
        },
        "total_time_s": round(time.time() - t_start, 1),
    }
    with open(common.TABLE_DIR / "classical_config.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("done. total", round(time.time() - t_start, 1), "s", flush=True)


if __name__ == "__main__":
    main()