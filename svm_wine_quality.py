# -*- coding: utf-8 -*-
"""
计算机实践三：支持向量机（SVM）大作业
数据集：UCI 波尔图红酒品质数据集 (Wine Quality - Red)

完整实现内容：
1. 数据获取（OpenML + 本地缓存兜底）、二分类标签构造、防泄露标准化与 8:2 划分
2. 任务 1：基础模型与核函数对比（Linear / Poly(degree=3) / RBF）
3. 任务 2：软间隔与超参数调优（RBF 核 GridSearchCV + 热力图 + 过拟合实验验证）
4. 任务 3：支持向量与对偶问题分析（支持向量总数/正负类分布/稀疏性验证/C与支持向量数关系实验）
5. 附加可视化：PCA 2D 空间 RBF 决策边界与支持向量分布图
"""

import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 非交互后端，确保无界面环境稳定出图
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ==================== 全局配置 ====================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_CSV_PATH = DATA_DIR / "wine_quality_red.csv"
RANDOM_STATE = 42

# 配置中文字体与学术风格图表样式
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
sns.set_theme(style="whitegrid", font="Microsoft YaHei")


# ==================== 1. 数据加载与预处理 ====================
def load_wine_data():
    """
    优先通过 sklearn.datasets.fetch_openml 获取 UCI 红酒品质数据集，
    同时缓存一份至 data/wine_quality_red.csv，保证离线演示时也可零失败运行。
    注：使用 parser='liac-arff' 规避 pandas 3.x + sklearn 1.9 的分类解析兼容性问题。
    """
    try:
        wine = fetch_openml(
            name="wine-quality-red",
            version=1,
            as_frame=True,
            parser="liac-arff",
        )
        X = wine.data.astype(float)
        y_raw = wine.target.astype(int)
        # 保存本地离线备份
        df_save = X.copy()
        df_save["quality"] = y_raw.values
        df_save.to_csv(LOCAL_CSV_PATH, index=False)
        source = "sklearn.datasets.fetch_openml(name='wine-quality-red')"
    except Exception as exc:
        if LOCAL_CSV_PATH.exists():
            df_local = pd.read_csv(LOCAL_CSV_PATH)
            X = df_local.drop(columns=["quality"]).astype(float)
            y_raw = df_local["quality"].astype(int)
            source = f"本地缓存 ({LOCAL_CSV_PATH.name})"
        else:
            raise RuntimeError(f"无法获取数据集: {exc}") from exc

    return X, y_raw, source


def preprocess_data(X: pd.DataFrame, y_raw: pd.Series):
    """
    构造二分类标签（>=6 为 +1 优质酒，<6 为 -1 普通酒），
    按 8:2 划分训练集/测试集，再仅用训练集拟合 StandardScaler 防止数据泄露。
    """
    y = np.where(y_raw.values >= 6, 1, -1)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 先划分再标准化，防止测试集分布信息泄露到训练过程
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    return X_train_raw, X_test_raw, X_train, X_test, y_train, y_test, scaler


def plot_eda_and_scaling(X_train_raw, X_train, y_raw, y):
    """图 1：原始评分分布、二分类均衡性及标准化前后特征尺度对比"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 子图 1：原始评分分布
    score_counts = pd.Series(y_raw).value_counts().sort_index()
    colors = ["#7B8FA1" if s < 6 else "#9B2226" for s in score_counts.index]
    bars = axes[0].bar(score_counts.index.astype(str), score_counts.values, color=colors, edgecolor="white")
    axes[0].axvline(x=2.5, color="#222222", linestyle="--", linewidth=1.2)
    axes[0].set_ylim(0, score_counts.max() * 1.18)
    axes[0].text(2.62, score_counts.max() * 1.07, "分界线 (≥6 优质酒)", fontsize=9.5, color="#9B2226", fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)}", ha="center", va="bottom", fontsize=9)
    axes[0].set_title("原始红酒品质评分分布 (N=1599)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("专家评分 (3~8 分)")
    axes[0].set_ylabel("样本数量")

    # 子图 2：二分类占比
    n_neg = int(np.sum(y == -1))
    n_pos = int(np.sum(y == 1))
    axes[1].pie(
        [n_pos, n_neg],
        labels=[f"优质酒 (+1)\n{n_pos} 条 ({n_pos/len(y)*100:.1f}%)", f"普通酒 (-1)\n{n_neg} 条 ({n_neg/len(y)*100:.1f}%)"],
        colors=["#9B2226", "#7B8FA1"],
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 10},
    )
    axes[1].set_title("二分类任务样本比例", fontsize=12, fontweight="bold")

    # 子图 3：标准化前后尺度对比（各特征标准差）
    raw_stds = X_train_raw.std().values
    scaled_stds = X_train.std(axis=0)
    idx = np.arange(len(X_train_raw.columns))
    axes[2].barh(idx - 0.18, raw_stds, height=0.35, color="#7B8FA1", label="标准化前 (Raw Std)")
    axes[2].barh(idx + 0.18, scaled_stds, height=0.35, color="#9B2226", label="标准化后 (Scaled Std=1)")
    axes[2].set_yticks(idx)
    axes[2].set_yticklabels(X_train_raw.columns, fontsize=8.5)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("特征标准差（对数刻度）")
    axes[2].set_title("StandardScaler 标准化效果对比", fontsize=12, fontweight="bold")
    axes[2].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    path = OUTPUT_DIR / "fig1_eda_distribution.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ==================== 2. 任务 1：基础模型与核函数对比 ====================
def run_task1_kernel_comparison(X_train, X_test, y_train, y_test):
    """对比 Linear、Poly(degree=3)、RBF 三种核函数在测试集上的准确率、F1 和训练耗时"""
    models_cfg = [
        ("Linear (线性核)", SVC(kernel="linear", random_state=RANDOM_STATE)),
        ("Poly (多项式核, d=3)", SVC(kernel="poly", degree=3, random_state=RANDOM_STATE)),
        ("RBF (高斯核)", SVC(kernel="rbf", random_state=RANDOM_STATE)),
    ]

    results = []
    for name, clf in models_cfg:
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_time_ms = (time.perf_counter() - t0) * 1000.0

        y_train_pred = clf.predict(X_train)
        y_test_pred = clf.predict(X_test)

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred, pos_label=1)
        n_sv = int(clf.n_support_.sum())

        results.append(
            {
                "kernel_label": name,
                "kernel": clf.kernel,
                "train_accuracy": round(float(train_acc), 4),
                "test_accuracy": round(float(test_acc), 4),
                "test_f1": round(float(test_f1), 4),
                "train_time_ms": round(float(train_time_ms), 2),
                "n_support_vectors": n_sv,
            }
        )

    # 绘图：任务 1 对比图
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    labels = [r["kernel_label"] for r in results]
    accs = [r["test_accuracy"] * 100 for r in results]
    f1s = [r["test_f1"] * 100 for r in results]
    times = [r["train_time_ms"] for r in results]

    x = np.arange(len(labels))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, accs, width=w, color="#2A6F97", label="测试集准确率 (Accuracy)")
    b2 = axes[0].bar(x + w / 2, f1s, width=w, color="#9B2226", label="测试集 F1-Score")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=10)
    axes[0].set_ylim(60, 88)
    axes[0].set_ylabel("指标得分 (%)")
    axes[0].set_title("任务 1：不同核函数分类性能对比", fontsize=12.5, fontweight="bold")
    axes[0].legend(loc="lower right")

    b3 = axes[1].bar(x, times, width=0.45, color=["#6C757D", "#CA6702", "#0A9396"])
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + max(times) * 0.02, f"{h:.2f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=10)
    axes[1].set_ylim(0, max(times) * 1.2)
    axes[1].set_ylabel("训练耗时 (毫秒 ms)")
    axes[1].set_title("任务 1：不同核函数训练耗时对比", fontsize=12.5, fontweight="bold")

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig2_kernel_comparison.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    return results, fig_path


# ==================== 3. 任务 2：软间隔与超参数调优 ====================
def run_task2_grid_search(X_train, X_test, y_train, y_test):
    """使用 GridSearchCV 针对 RBF 核搜索最优 C 和 gamma，绘制热力图，并做极端参数过拟合验证"""
    C_range = [0.01, 0.1, 1, 10, 100]
    gamma_range = [0.001, 0.01, 0.1, 1, 10]
    param_grid = {"C": C_range, "gamma": gamma_range}

    grid_search = GridSearchCV(
        estimator=SVC(kernel="rbf", random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        return_train_score=True,
    )
    t0 = time.perf_counter()
    grid_search.fit(X_train, y_train)
    gs_time_s = time.perf_counter() - t0

    mean_scores = grid_search.cv_results_["mean_test_score"].reshape(len(C_range), len(gamma_range))
    mean_train_scores = grid_search.cv_results_["mean_train_score"].reshape(len(C_range), len(gamma_range))

    best_C = grid_search.best_params_["C"]
    best_gamma = grid_search.best_params_["gamma"]
    best_cv_acc = float(grid_search.best_score_)

    # 绘制热力图（横轴 gamma，纵轴 C）
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    heatmap_df = pd.DataFrame(
        mean_scores * 100,
        index=[str(c) for c in C_range],
        columns=[str(g) for g in gamma_range],
    )
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "5 折交叉验证平均准确率 (%)"},
        ax=ax,
        annot_kws={"size": 11, "weight": "bold"},
    )
    # 标出最优单元格边框
    best_row = C_range.index(best_C)
    best_col = gamma_range.index(best_gamma)
    ax.add_patch(
        plt.Rectangle(
            (best_col, best_row),
            1,
            1,
            fill=False,
            edgecolor="#003049",
            lw=3.2,
            clip_on=False,
        )
    )
    ax.set_xlabel(r"核参数 $\gamma$", fontsize=12, fontweight="bold")
    ax.set_ylabel(r"惩罚系数 $C$", fontsize=12, fontweight="bold")
    ax.set_title(
        f"任务 2：RBF-SVM 网格搜索 5 折交叉验证准确率热力图 (%)\n最优组合：C = {best_C}, γ = {best_gamma} (CV 准确率 = {best_cv_acc*100:.2f}%)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig3_gridsearch_heatmap.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    # 极端参数过拟合实证实验（回应任务 2 思考题）
    extreme_cases = [
        ("最优参数", best_C, best_gamma),
        ("极大 C (C=10000, γ=best)", 10000, best_gamma),
        ("极大 γ (C=best, γ=10)", best_C, 10),
        ("双极大 (C=10000, γ=10)", 10000, 10),
    ]
    extreme_results = []
    for label, c_val, g_val in extreme_cases:
        clf = SVC(kernel="rbf", C=c_val, gamma=g_val, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, clf.predict(X_train))
        te_acc = accuracy_score(y_test, clf.predict(X_test))
        extreme_results.append(
            {
                "case": label,
                "C": c_val,
                "gamma": g_val,
                "train_accuracy": round(float(tr_acc), 4),
                "test_accuracy": round(float(te_acc), 4),
                "generalization_gap": round(float(tr_acc - te_acc), 4),
                "n_support_vectors": int(clf.n_support_.sum()),
            }
        )

    return (
        {
            "C_range": C_range,
            "gamma_range": gamma_range,
            "cv_mean_accuracy_matrix": np.round(mean_scores, 4).tolist(),
            "cv_train_accuracy_matrix": np.round(mean_train_scores, 4).tolist(),
            "best_C": best_C,
            "best_gamma": best_gamma,
            "best_cv_accuracy": round(best_cv_acc, 4),
            "grid_search_time_s": round(float(gs_time_s), 2),
            "extreme_overfit_experiments": extreme_results,
        },
        fig_path,
    )


# ==================== 4. 任务 3：支持向量与对偶问题 ====================
def run_task3_support_vectors(X_train, X_test, y_train, y_test, best_C, best_gamma):
    """使用最优参数在全部训练集上重训模型，分析支持向量分布、对偶系数与参数 C 的影响"""
    t0 = time.perf_counter()
    best_model = SVC(kernel="rbf", C=best_C, gamma=best_gamma, random_state=RANDOM_STATE)
    best_model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - t0) * 1000.0

    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, pos_label=1)
    cm = confusion_matrix(y_test, y_test_pred, labels=[-1, 1])

    # classes_ 排序通常为 [-1, 1]
    class_to_nsv = {int(cls): int(cnt) for cls, cnt in zip(best_model.classes_, best_model.n_support_)}
    n_sv_neg = class_to_nsv[-1]
    n_sv_pos = class_to_nsv[1]
    n_sv_total = n_sv_neg + n_sv_pos
    n_train = len(y_train)
    sv_ratio = n_sv_total / n_train

    # 对偶变量 alpha 分析（dual_coef_ 中存储的是 y_i * alpha_i）
    alphas = np.abs(best_model.dual_coef_.ravel())
    n_bounded_sv = int(np.sum(np.isclose(alphas, best_C, rtol=1e-4)))
    n_free_sv = int(n_sv_total - n_bounded_sv)

    # 思考题 (c) 实证实验：固定 gamma=best_gamma，改变 C 观察支持向量数量变化
    c_sweep = [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100, 500]
    sweep_records = []
    for c_val in c_sweep:
        clf = SVC(kernel="rbf", C=c_val, gamma=best_gamma, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        sv_cnt = int(clf.n_support_.sum())
        tr_a = accuracy_score(y_train, clf.predict(X_train))
        te_a = accuracy_score(y_test, clf.predict(X_test))
        sweep_records.append(
            {
                "C": c_val,
                "n_sv": sv_cnt,
                "sv_ratio": round(sv_cnt / n_train, 4),
                "train_acc": round(float(tr_a), 4),
                "test_acc": round(float(te_a), 4),
            }
        )

    # 图 4：左图 C 对支持向量数量与准确率的影响，右图 最优模型测试集混淆矩阵
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    c_vals = [r["C"] for r in sweep_records]
    sv_ratios = [r["sv_ratio"] * 100 for r in sweep_records]
    tr_accs = [r["train_acc"] * 100 for r in sweep_records]
    te_accs = [r["test_acc"] * 100 for r in sweep_records]

    ax1 = axes[0]
    l1 = ax1.plot(c_vals, sv_ratios, marker="o", linewidth=2.4, color="#9B2226", label="支持向量占比 (%)")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"惩罚系数 $C$（对数刻度，固定 $\gamma$=" + f"{best_gamma}）", fontsize=11, fontweight="bold")
    ax1.set_ylabel("支持向量占比 (%)", color="#9B2226", fontsize=11, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#9B2226")
    ax1.axvline(x=best_C, color="#003049", linestyle="--", linewidth=1.3, alpha=0.8)
    ax1.text(best_C * 1.15, max(sv_ratios) * 0.96, f"最优 C={best_C}", color="#003049", fontsize=9.5, fontweight="bold")

    ax2 = ax1.twinx()
    l2 = ax2.plot(c_vals, tr_accs, marker="s", linestyle="--", linewidth=1.8, color="#2A6F97", label="训练集准确率 (%)")
    l3 = ax2.plot(c_vals, te_accs, marker="^", linewidth=2.2, color="#0A9396", label="测试集准确率 (%)")
    ax2.set_ylabel("分类准确率 (%)", color="#0A9396", fontsize=11, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#0A9396")
    ax2.set_ylim(50, 103)

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.8, frameon=True)
    ax1.set_title("任务 3：惩罚系数 C 与支持向量占比/准确率关系", fontsize=12, fontweight="bold")

    # 右图：混淆矩阵
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["预测: 普通酒 (-1)", "预测: 优质酒 (+1)"],
        yticklabels=["真实: 普通酒 (-1)", "真实: 优质酒 (+1)"],
        ax=axes[1],
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
    )
    axes[1].set_title(
        f"最优 RBF-SVM 测试集混淆矩阵\nAccuracy={test_acc*100:.2f}%, F1={test_f1*100:.2f}%",
        fontsize=12,
        fontweight="bold",
    )

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig4_c_vs_support_vectors.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    # 图 5：PCA 2D 空间直观演示 RBF 决策边界与支持向量
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_train_2d = pca.fit_transform(X_train)
    svm_2d = SVC(kernel="rbf", C=best_C, gamma=best_gamma, random_state=RANDOM_STATE)
    svm_2d.fit(X_train_2d, y_train)

    fig2, ax = plt.subplots(figsize=(8.4, 5.8))
    x_min, x_max = X_train_2d[:, 0].min() - 0.8, X_train_2d[:, 0].max() + 0.8
    y_min, y_max = X_train_2d[:, 1].min() - 0.8, X_train_2d[:, 1].max() + 0.8
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 260), np.linspace(y_min, y_max, 260))
    Z = svm_2d.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    ax.contourf(xx, yy, Z, levels=20, cmap="RdBu_r", alpha=0.28)
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors=["#457B9D", "#1D3557", "#9B2226"], linestyles=["--", "-", "--"], linewidths=[1.3, 2.2, 1.3])

    # 绘制普通样本与支持向量
    sv_mask = np.zeros(len(y_train), dtype=bool)
    sv_mask[svm_2d.support_] = True

    ax.scatter(X_train_2d[(y_train == -1) & (~sv_mask), 0], X_train_2d[(y_train == -1) & (~sv_mask), 1], c="#457B9D", s=24, alpha=0.55, label="普通酒 (-1) 非支持向量")
    ax.scatter(X_train_2d[(y_train == 1) & (~sv_mask), 0], X_train_2d[(y_train == 1) & (~sv_mask), 1], c="#9B2226", s=24, alpha=0.55, label="优质酒 (+1) 非支持向量")
    ax.scatter(
        X_train_2d[sv_mask, 0],
        X_train_2d[sv_mask, 1],
        facecolors="none",
        edgecolors="#1B1B1B",
        s=38,
        linewidths=0.75,
        alpha=0.58,
        label=f"支持向量 (PCA 2D 演示, n={len(svm_2d.support_)})",
    )
    ax.set_xlabel(f"主成分 PC1 (方差解释率 {pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=11)
    ax.set_ylabel(f"主成分 PC2 (方差解释率 {pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=11)
    ax.set_title(
        f"附加可视化：PCA 二维投影空间中的 RBF-SVM 决策边界与支持向量\n(C={best_C}, γ={best_gamma}；实线为决策边界 f(x)=0，虚线为间隔边界 f(x)=±1)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    plt.tight_layout()
    fig5_path = OUTPUT_DIR / "fig5_pca_decision_boundary.png"
    plt.savefig(fig5_path, bbox_inches="tight")
    plt.close(fig2)

    report_text = classification_report(
        y_test, y_test_pred, target_names=["普通酒 (-1)", "优质酒 (+1)"], digits=4
    )

    return (
        {
            "best_C": best_C,
            "best_gamma": best_gamma,
            "train_time_ms": round(float(train_time_ms), 2),
            "train_accuracy": round(float(train_acc), 4),
            "test_accuracy": round(float(test_acc), 4),
            "test_f1": round(float(test_f1), 4),
            "n_train_samples": int(n_train),
            "n_support_vectors_total": int(n_sv_total),
            "n_support_vectors_pos": int(n_sv_pos),
            "n_support_vectors_neg": int(n_sv_neg),
            "support_vector_ratio": round(float(sv_ratio), 4),
            "n_free_sv": int(n_free_sv),
            "n_bounded_sv": int(n_bounded_sv),
            "confusion_matrix": cm.tolist(),
            "classification_report": report_text,
            "c_sweep_experiments": sweep_records,
            "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        },
        fig_path,
        fig5_path,
    )


# ==================== 主流程入口 ====================
def main():
    print("=" * 72)
    print("计算机实践三：支持向量机（SVM）大作业 —— UCI 红酒品质二分类")
    print("=" * 72)

    # 1. 加载与预处理
    X, y_raw, source = load_wine_data()
    X_train_raw, X_test_raw, X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y_raw)
    fig1 = plot_eda_and_scaling(X_train_raw, X_train, y_raw, np.where(y_raw.values >= 6, 1, -1))

    print(f"\n[数据概况] 来源: {source}")
    print(f"  总样本数: {len(X)} | 特征维度: {X.shape[1]}")
    print(f"  优质酒 (+1, ≥6分): {int(np.sum(y_raw >= 6))} ({np.mean(y_raw >= 6)*100:.2f}%)")
    print(f"  普通酒 (-1, <6分): {int(np.sum(y_raw < 6))} ({np.mean(y_raw < 6)*100:.2f}%)")
    print(f"  训练集大小: {len(y_train)} (80%) | 测试集大小: {len(y_test)} (20%)")
    print(f"  标准化后训练集特征均值范围: [{X_train.mean(axis=0).min():.2e}, {X_train.mean(axis=0).max():.2e}]")
    print(f"  标准化后训练集特征方差范围: [{X_train.var(axis=0).min():.4f}, {X_train.var(axis=0).max():.4f}]")

    # 2. 任务 1
    print("\n" + "-" * 72)
    print("[任务 1] 基础模型与核函数对比（Linear / Poly(d=3) / RBF）")
    print("-" * 72)
    task1_results, fig2 = run_task1_kernel_comparison(X_train, X_test, y_train, y_test)
    df_t1 = pd.DataFrame(task1_results)[["kernel_label", "train_accuracy", "test_accuracy", "test_f1", "train_time_ms", "n_support_vectors"]]
    print(df_t1.to_string(index=False))

    # 3. 任务 2
    print("\n" + "-" * 72)
    print("[任务 2] RBF 核软间隔与超参数调优 (GridSearchCV, 5-fold)")
    print("-" * 72)
    task2_results, fig3 = run_task2_grid_search(X_train, X_test, y_train, y_test)
    print(f"  最优超参数: C = {task2_results['best_C']}, gamma = {task2_results['best_gamma']}")
    print(f"  5 折交叉验证最优平均准确率: {task2_results['best_cv_accuracy']*100:.2f}%")
    print(f"  网格搜索总耗时: {task2_results['grid_search_time_s']} s")
    print("\n  极端参数过拟合实证对比:")
    print(pd.DataFrame(task2_results["extreme_overfit_experiments"]).to_string(index=False))

    # 4. 任务 3
    print("\n" + "-" * 72)
    print("[任务 3] 支持向量与对偶问题（核心加分项）")
    print("-" * 72)
    task3_results, fig4, fig5 = run_task3_support_vectors(
        X_train,
        X_test,
        y_train,
        y_test,
        task2_results["best_C"],
        task2_results["best_gamma"],
    )
    print(f"  全训练集重训最优模型 (C={task3_results['best_C']}, gamma={task3_results['best_gamma']}):")
    print(f"  - 训练集准确率: {task3_results['train_accuracy']*100:.2f}%")
    print(f"  - 测试集准确率: {task3_results['test_accuracy']*100:.2f}% | F1-Score: {task3_results['test_f1']*100:.2f}%")
    print(f"  - 支持向量总数: {task3_results['n_support_vectors_total']} / {task3_results['n_train_samples']} ({task3_results['support_vector_ratio']*100:.2f}%)")
    print(f"    * 优质酒 (正类 +1) 支持向量数: {task3_results['n_support_vectors_pos']}")
    print(f"    * 普通酒 (负类 -1) 支持向量数: {task3_results['n_support_vectors_neg']}")
    print(f"    * 其中自由支持向量 (0 < α < C): {task3_results['n_free_sv']}，边界/松弛支持向量 (α = C): {task3_results['n_bounded_sv']}")
    print("\n  惩罚系数 C 对支持向量数量的影响实验:")
    print(pd.DataFrame(task3_results["c_sweep_experiments"]).to_string(index=False))
    print("\n  测试集详细分类报告:")
    print(task3_results["classification_report"])

    # 保存结构化结果 JSON
    summary = {
        "dataset": {
            "source": source,
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "feature_names": list(X.columns),
            "n_pos": int(np.sum(y_raw >= 6)),
            "n_neg": int(np.sum(y_raw < 6)),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "score_distribution": {str(k): int(v) for k, v in pd.Series(y_raw).value_counts().sort_index().items()},
        },
        "task1": task1_results,
        "task2": task2_results,
        "task3": task3_results,
        "figures": [str(p.name) for p in [fig1, fig2, fig3, fig4, fig5]],
    }
    json_path = OUTPUT_DIR / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[完成] 所有实验图表与结果已保存至: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
