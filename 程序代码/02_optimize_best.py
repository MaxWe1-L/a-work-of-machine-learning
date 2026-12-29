# -*- coding: utf-8 -*-
"""
02_optimize_best.py
-------------------
基础题（优化部分）：对基础实验中表现最好的模型（MLP）进行优化，并在同一测试集上验证效果。

优化手段：
  1) 特征方案对比：HOG / 颜色直方图 / 空间网格颜色 / 组合特征 / PCA 降维 / SelectKBest 特征选择
  2) 超参数搜索：隐藏层结构 × L2 正则系数 alpha，再细化学习率与批大小
  3) 数据增强：在特征层面加入训练集的水平翻转样本（45000 -> 90000）

输出：05_结果表格/feature_ablation.csv、hyperparam_search.csv、optimization_summary.csv 等
      04_结果图/fig11~fig15*.png
"""
import gc
import importlib.util
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

import common

warnings.filterwarnings("ignore")
plt = common.setup_matplotlib()

SEED = 42
FEATURE_KIND = "hog_color_spatial"


def _load_train_mlp():
    spec = importlib.util.spec_from_file_location(
        "classical_models", Path(__file__).with_name("01_classical_models.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.train_mlp


train_mlp = _load_train_mlp()


def main():
    t_start = time.time()
    x, y, xt, yt = common.load_cifar10()
    F_tr_all = common.get_features(x, "train", FEATURE_KIND)
    F_te = common.get_features(xt, "test", FEATURE_KIND)
    idx = np.load(common.TABLE_DIR / "data_split_indices.npz")
    idx_tr, idx_val = idx["train_idx"], idx["val_idx"]

    X_tr, y_tr = F_tr_all[idx_tr], y[idx_tr]
    X_val, y_val = F_tr_all[idx_val], y[idx_val]
    scaler = StandardScaler().fit(X_tr)
    S_tr, S_val, S_te = scaler.transform(X_tr), scaler.transform(X_val), scaler.transform(F_te)

    # 基线模型（来自 01 脚本的结果）
    base_metrics = pd.read_csv(common.TABLE_DIR / "classical_metrics.csv")
    best_key = base_metrics.loc[base_metrics["accuracy"].idxmax(), "model_key"]
    base_mlp = base_metrics[base_metrics["model_key"] == "mlp"].iloc[0]
    base_acc, base_f1 = float(base_mlp["accuracy"]), float(base_mlp["macro_f1"])
    print(f"基础题最优模型: {best_key} | baseline MLP test acc={base_acc:.4f} macroF1={base_f1:.4f}")
    assert best_key == "mlp", "本脚本按 MLP 为最优模型设计"

    # ================================================================
    # 1) 特征方案对比（模型配置固定为基线：hidden=(256,128), alpha=1e-4, lr=1e-3）
    # ================================================================
    print("\n===== 1) 特征方案对比 =====", flush=True)
    rows = []

    def eval_config(name, Str, Sval, Ste):
        t0 = time.time()
        mlp, hist, best_ep, best_val = train_mlp(Str, y_tr, Sval, y_val, hidden=(256, 128),
                                                 alpha=1e-4, lr=1e-3, batch=256,
                                                 max_epochs=40, patience=8)
        te_acc = accuracy_score(yt, mlp.predict(Ste))
        rows.append({"feature_scheme": name, "dim": int(Str.shape[1]),
                     "val_acc": round(float(best_val), 4), "test_acc": round(float(te_acc), 4),
                     "best_epoch": int(best_ep), "epochs_run": len(hist),
                     "time_s": round(time.time() - t0, 1)})
        print(f"  {name}: dim={Str.shape[1]} val={best_val:.4f} test={te_acc:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    # (a) HOG / 颜色 / 空间颜色 / 组合
    def scaled(tr, va, te):
        sc = StandardScaler().fit(tr)
        return sc.transform(tr).astype(np.float32), sc.transform(va).astype(np.float32), sc.transform(te).astype(np.float32)

    slices = {
        "HOG 324维": slice(0, 324),
        "颜色直方图 48维": slice(324, 372),
        "HOG+颜色直方图 372维": slice(0, 372),
        "HOG+颜色+空间网格 756维（基线特征）": slice(0, 756),
    }
    for name, sl in slices.items():
        Str, Sval, Ste = scaled(X_tr[:, sl], X_val[:, sl], F_te[:, sl])
        eval_config(name, Str, Sval, Ste)

    # (b) PCA 降维（在 756 维标准化特征上）
    pca256 = PCA(n_components=256, random_state=SEED).fit(S_tr)
    P_tr, P_val, P_te = pca256.transform(S_tr), pca256.transform(S_val), pca256.transform(S_te)
    evr = float(pca256.explained_variance_ratio_.sum())
    print(f"  PCA 256 累计解释方差比: {evr:.4f}", flush=True)
    eval_config("756维+PCA(256)", P_tr.astype(np.float32), P_val.astype(np.float32), P_te.astype(np.float32))
    eval_config("756维+PCA(128)", P_tr[:, :128].astype(np.float32), P_val[:, :128].astype(np.float32),
                P_te[:, :128].astype(np.float32))
    eval_config("756维+PCA(64)", P_tr[:, :64].astype(np.float32), P_val[:, :64].astype(np.float32),
                P_te[:, :64].astype(np.float32))

    # (c) SelectKBest 特征选择
    for k in (300, 500):
        sel = SelectKBest(f_classif, k=k).fit(S_tr, y_tr)
        eval_config(f"756维+SelectKBest(k={k})",
                    sel.transform(S_tr).astype(np.float32),
                    sel.transform(S_val).astype(np.float32),
                    sel.transform(S_te).astype(np.float32))

    # (d) 原始像素（3072 维，0-1 归一化，不做标准化）
    X_raw_tr = (x[idx_tr].reshape(len(idx_tr), -1).astype(np.float32) / 255.0)
    X_raw_val = (x[idx_val].reshape(len(idx_val), -1).astype(np.float32) / 255.0)
    X_raw_te = (xt.reshape(len(xt), -1).astype(np.float32) / 255.0)
    eval_config("原始像素 3072维（0-1归一化）", X_raw_tr, X_raw_val, X_raw_te)
    del X_raw_tr, X_raw_val, X_raw_te
    gc.collect()
    del P_tr, P_val, P_te, pca256
    gc.collect()

    df_feat = pd.DataFrame(rows)
    df_feat.to_csv(common.TABLE_DIR / "feature_ablation.csv", index=False, encoding="utf-8-sig")
    print(df_feat.to_string(index=False), flush=True)

    # 图11：特征方案对比（按验证准确率排序的横向柱状图）
    d = df_feat.sort_values("val_acc")
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    colors = ["#C44E52" if "基线" in n else "#4C72B0" for n in d["feature_scheme"]]
    b = ax.barh(np.arange(len(d)), d["val_acc"] * 100, color=colors)
    for bb, v in zip(b, d["val_acc"] * 100):
        ax.text(bb.get_width() + 0.3, bb.get_y() + bb.get_height() / 2, f"{v:.1f}",
                va="center", fontsize=8)
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels([f"{n}（{dim}维）" for n, dim in zip(d["feature_scheme"], d["dim"])], fontsize=8.5)
    ax.set_xlabel("验证集准确率 (%)")
    ax.set_xlim(0, max(d["val_acc"] * 100) + 6)
    ax.set_title("不同特征方案下 MLP 的验证准确率对比（模型配置相同）")
    fig.tight_layout()
    fig.savefig(common.FIG_DIR / "fig11_feature_ablation.png")
    plt.close(fig)

    # ================================================================
    # 2) 超参数搜索：隐藏层结构 × alpha（在 756 维基线特征上）
    # ================================================================
    print("\n===== 2) 超参数搜索 =====", flush=True)
    grid_rows = []
    hidden_list = [(128, 64), (256, 128), (512, 256), (512, 256, 128)]
    alpha_list = [1e-4, 1e-2, 1e-1]
    for hidden in hidden_list:
        for alpha in alpha_list:
            t0 = time.time()
            mlp, hist, best_ep, best_val = train_mlp(S_tr, y_tr, S_val, y_val, hidden=hidden,
                                                     alpha=alpha, lr=1e-3, batch=256,
                                                     max_epochs=40, patience=8)
            te_acc = accuracy_score(yt, mlp.predict(S_te))
            grid_rows.append({"hidden": str(hidden), "alpha": alpha, "lr": 1e-3, "batch": 256,
                              "val_acc": round(float(best_val), 4), "test_acc": round(float(te_acc), 4),
                              "best_epoch": int(best_ep), "epochs_run": len(hist),
                              "time_s": round(time.time() - t0, 1)})
            print(f"  hidden={hidden} alpha={alpha:g}: val={best_val:.4f} test={te_acc:.4f} "
                  f"epoch={best_ep} ({time.time() - t0:.0f}s)", flush=True)
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(common.TABLE_DIR / "hyperparam_search.csv", index=False, encoding="utf-8-sig")

    best_row = df_grid.loc[df_grid["val_acc"].idxmax()]
    best_hidden = eval(best_row["hidden"])
    best_alpha = float(best_row["alpha"])
    print(f"  第一轮最优: hidden={best_hidden}, alpha={best_alpha:g}, "
          f"val={best_row['val_acc']:.4f}", flush=True)

    # 图12：超参数搜索热力图
    piv = df_grid.pivot_table(index="hidden", columns="alpha", values="val_acc")
    piv = piv.reindex([str(h) for h in hidden_list])
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    im = ax.imshow(piv.values * 100, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(alpha_list)))
    ax.set_xticklabels([f"{a:g}" for a in alpha_list])
    ax.set_yticks(range(len(hidden_list)))
    ax.set_yticklabels([str(h) for h in hidden_list], fontsize=8.5)
    ax.set_xlabel("L2 正则系数 alpha")
    ax.set_ylabel("隐藏层结构 hidden_layer_sizes")
    ax.set_title("MLP 超参数搜索：验证集准确率 (%)")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j] * 100 if not np.isnan(piv.values[i, j]) else float("nan")
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if v > np.nanmean(piv.values) * 100 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(common.FIG_DIR / "fig12_hyperparam_search.png")
    plt.close(fig)

    # 第二轮：在最优 hidden/alpha 上细化学习率与 batch size
    refine_rows = []
    for lr, bs in [(5e-4, 256), (2e-3, 256), (1e-3, 128)]:
        t0 = time.time()
        mlp, hist, best_ep, best_val = train_mlp(S_tr, y_tr, S_val, y_val, hidden=best_hidden,
                                                 alpha=best_alpha, lr=lr, batch=bs,
                                                 max_epochs=40, patience=8)
        te_acc = accuracy_score(yt, mlp.predict(S_te))
        refine_rows.append({"hidden": str(best_hidden), "alpha": best_alpha, "lr": lr, "batch": bs,
                            "val_acc": round(float(best_val), 4), "test_acc": round(float(te_acc), 4),
                            "best_epoch": int(best_ep), "epochs_run": len(hist),
                            "time_s": round(time.time() - t0, 1)})
        print(f"  refine lr={lr:g} batch={bs}: val={best_val:.4f} test={te_acc:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    df_refine = pd.DataFrame(refine_rows)
    df_grid_all = pd.concat([df_grid, df_refine], ignore_index=True)
    df_grid_all.to_csv(common.TABLE_DIR / "hyperparam_search.csv", index=False, encoding="utf-8-sig")

    cand = df_grid_all.copy()
    cand["key"] = cand["hidden"] + "|" + cand["alpha"].astype(str) + "|" + cand["lr"].astype(str) + "|" + cand["batch"].astype(str)
    best_all = cand.loc[cand["val_acc"].idxmax()]
    best_hidden = eval(best_all["hidden"])
    best_alpha = float(best_all["alpha"])
    best_lr = float(best_all["lr"])
    best_batch = int(best_all["batch"])
    best_val_noaug = float(best_all["val_acc"])
    print(f"  超参数搜索最优: hidden={best_hidden} alpha={best_alpha:g} lr={best_lr:g} "
          f"batch={best_batch} val={best_val_noaug:.4f}", flush=True)

    # ================================================================
    # 3) 数据增强：把 45000 张训练图的水平翻转图也提取特征，扩充为 90000 个训练样本
    # ================================================================
    print("\n===== 3) 训练集水平翻转数据增强 =====", flush=True)
    xf = x[idx_tr][:, :, ::-1, :]
    Ff = np.hstack([common.extract_hog(xf), common.extract_color_hist(xf),
                    common.extract_spatial_color(xf)])
    Sf = scaler.transform(Ff).astype(np.float32)
    S_aug = np.vstack([S_tr, Sf])
    y_aug = np.concatenate([y_tr, y_tr])
    print("  augmented train:", S_aug.shape, flush=True)

    t0 = time.time()
    mlp_aug, hist_aug, ep_aug, val_aug = train_mlp(S_aug, y_aug, S_val, y_val, hidden=best_hidden,
                                                   alpha=best_alpha, lr=best_lr, batch=best_batch,
                                                   max_epochs=40, patience=8)
    te_aug = accuracy_score(yt, mlp_aug.predict(S_te))
    print(f"  +翻转增强: val={val_aug:.4f} test={te_aug:.4f} best_epoch={ep_aug} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # 也测试一次“基线超参 + 翻转增强”，用于判断增益来源
    t0 = time.time()
    mlp_aug0, hist_aug0, ep_aug0, val_aug0 = train_mlp(S_aug, y_aug, S_val, y_val, hidden=(256, 128),
                                                       alpha=1e-4, lr=1e-3, batch=256,
                                                       max_epochs=40, patience=8)
    te_aug0 = accuracy_score(yt, mlp_aug0.predict(S_te))
    print(f"  基线超参+翻转增强: val={val_aug0:.4f} test={te_aug0:.4f} ({time.time() - t0:.0f}s)", flush=True)

    # ================================================================
    # 4) 汇总优化步骤并保存最终优化模型
    # ================================================================
    steps = [
        {"step": "0. 基线 MLP", "desc": "756维特征 + hidden=(256,128), alpha=1e-4, lr=1e-3, batch=256",
         "val_acc": None, "test_acc": round(base_acc, 4)},
        {"step": "1. 特征方案对比最优", "desc": "验证集上最优的特征方案（见 feature_ablation.csv）",
         "val_acc": round(float(df_feat["val_acc"].max()), 4), "test_acc": None},
        {"step": "2. 超参数搜索最优（未增强）",
         "desc": f"hidden={best_hidden}, alpha={best_alpha:g}, lr={best_lr:g}, batch={best_batch}",
         "val_acc": round(best_val_noaug, 4), "test_acc": round(float(best_all["test_acc"]), 4)},
        {"step": "3. 基线超参 + 翻转增强", "desc": "45k->90k 训练样本",
         "val_acc": round(float(val_aug0), 4), "test_acc": round(float(te_aug0), 4)},
        {"step": "4. 最优超参 + 翻转增强", "desc": "最终候选 A",
         "val_acc": round(float(val_aug), 4), "test_acc": round(float(te_aug), 4)},
    ]
    df_steps = pd.DataFrame(steps)
    df_steps.to_csv(common.TABLE_DIR / "optimization_summary.csv", index=False,
                    encoding="utf-8-sig")
    print(df_steps.to_string(index=False), flush=True)

    # 根据验证集准确率选择最终优化模型
    if val_aug >= best_val_noaug:
        final_model, final_hist = mlp_aug, hist_aug
        final_val, final_epoch = float(val_aug), int(ep_aug)
        final_desc = f"hidden={best_hidden}, alpha={best_alpha:g}, lr={best_lr:g}, batch={best_batch} + 水平翻转增强(90k)"
    else:
        final_model, final_hist = None, None
        final_val = best_val_noaug
        final_epoch = int(best_all["best_epoch"])
        final_desc = f"hidden={best_hidden}, alpha={best_alpha:g}, lr={best_lr:g}, batch={best_batch}"

    if final_model is None:
        # 重新训练一次最优超参模型以保留历史与模型
        final_model, final_hist, final_epoch, final_val = train_mlp(
            S_tr, y_tr, S_val, y_val, hidden=best_hidden, alpha=best_alpha, lr=best_lr,
            batch=best_batch, max_epochs=40, patience=8)

    y_pred = final_model.predict(S_te)
    m = common.compute_metrics(yt, y_pred)
    print(f"最终优化 MLP: test acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f}", flush=True)

    pd.DataFrame(m["report"]).T.to_csv(common.TABLE_DIR / "report_optimized_mlp.csv",
                                       encoding="utf-8-sig")
    pd.DataFrame(m["confusion_matrix"], index=common.LABEL_EN, columns=common.LABEL_EN).to_csv(
        common.TABLE_DIR / "confusion_matrix_optimized_mlp.csv", encoding="utf-8-sig")
    np.savez(common.TABLE_DIR / "optimized_mlp_predictions.npz", y_test=yt, y_pred=y_pred)
    final_hist.to_csv(common.TABLE_DIR / "optimized_mlp_history.csv", index=False,
                      encoding="utf-8-sig")

    common.plot_confusion_matrix(
        m["confusion_matrix"], common.FIG_DIR / "fig14_opt_confusion_mlp.png",
        f"优化后 MLP 测试集混淆矩阵（准确率 {m['accuracy'] * 100:.2f}%）")

    # 图13：优化前后对比
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    metrics_names = ["准确率", "宏平均 F1"]
    base_vals = [base_acc * 100, base_f1 * 100]
    opt_vals = [m["accuracy"] * 100, m["macro_f1"] * 100]
    xx = np.arange(2)
    w = 0.35
    b1 = ax.bar(xx - w / 2, base_vals, w, label="基线 MLP", color="#8DA0CB")
    b2 = ax.bar(xx + w / 2, opt_vals, w, label="优化后 MLP", color="#C44E52")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5,
                f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=9)
    for i in range(2):
        ax.annotate(f"+{opt_vals[i] - base_vals[i]:.2f}",
                    xy=(xx[i] + w / 2, opt_vals[i]), xytext=(xx[i] + w / 2, opt_vals[i] + 3.2),
                    ha="center", fontsize=9, color="#C44E52", fontweight="bold")
    ax.set_xticks(xx); ax.set_xticklabels(metrics_names)
    ax.set_ylim(0, 100)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("基础题：MLP 优化前后测试集表现对比")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(common.FIG_DIR / "fig13_opt_before_after.png")
    plt.close(fig)

    # 图15：优化后 MLP 训练曲线
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.plot(final_hist["epoch"], final_hist["train_loss"], "o-", ms=3, label="训练损失", color="#4C72B0")
    ax.plot(final_hist["epoch"], final_hist["val_loss"], "s-", ms=3, label="验证损失", color="#DD8452")
    ax.set_yscale("log")
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10])
    ax.set_yticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.axvline(final_epoch, ls="--", color="gray", lw=1)
    ax.set_xlabel("训练轮次（epoch）"); ax.set_ylabel("损失（对数坐标）")
    ax.set_title("优化后 MLP 训练/验证损失变化曲线")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(final_hist["epoch"], final_hist["train_acc"], "o-", ms=3, label="训练准确率", color="#4C72B0")
    ax.plot(final_hist["epoch"], final_hist["val_acc"], "s-", ms=3, label="验证准确率", color="#DD8452")
    ax.axvline(final_epoch, ls="--", color="gray", lw=1)
    ax.annotate(f"最优 epoch={final_epoch}，val={final_val * 100:.2f}%",
                xy=(final_epoch, final_val), xytext=(final_epoch + 2.0, 0.70), fontsize=8,
                color="gray", arrowprops=dict(arrowstyle="->", color="gray"))
    ax.set_xlabel("训练轮次（epoch）"); ax.set_ylabel("准确率")
    ax.set_title("优化后 MLP 训练/验证准确率变化曲线")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(common.FIG_DIR / "fig15_opt_training_curve.png")
    plt.close(fig)

    cfg = {
        "baseline_test_acc": round(base_acc, 4), "baseline_macro_f1": round(base_f1, 4),
        "final_desc": final_desc,
        "final_val_acc": round(final_val, 4), "final_best_epoch": int(final_epoch),
        "final_test_acc": round(float(m["accuracy"]), 4),
        "final_macro_f1": round(float(m["macro_f1"]), 4),
        "final_macro_precision": round(float(m["macro_precision"]), 4),
        "final_macro_recall": round(float(m["macro_recall"]), 4),
        "best_hidden": str(best_hidden), "best_alpha": best_alpha,
        "best_lr": best_lr, "best_batch": best_batch,
        "pca256_explained_var": round(evr, 4),
        "total_time_s": round(time.time() - t_start, 1),
    }
    with open(common.TABLE_DIR / "optimization_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(json.dumps(cfg, ensure_ascii=False, indent=2), flush=True)
    print("done. total", round(time.time() - t_start, 1), "s", flush=True)


if __name__ == "__main__":
    main()