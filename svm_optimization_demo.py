# -*- coding: utf-8 -*-
"""
支持向量机（SVM）精度提升专项演示脚本
严格遵循零数据泄露原则：
- 保持与原作业完全相同的 8:2 训练集/测试集划分（random_state=42, stratify=y）
- 所有预处理、特征工程、超参数搜索均封装在 Pipeline 内，仅通过训练集交叉验证（CV）选优
- 最终统一在未触碰的同一份 320 条测试集上做公平对比
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import fetch_openml
from sklearn.ensemble import BaggingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "wine_quality_red.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
sns.set_theme(style="whitegrid", font="Microsoft YaHei")


class WineChemistryFeatureEngineer(BaseEstimator, TransformerMixin):
    """基于葡萄酒化学领域知识构造的比值与交互特征（无监督确定性变换，零数据泄露）"""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = df.copy()
        # 1. 游离二氧化硫占总二氧化硫比例（反映保鲜抗氧化效率）
        out["free_so2_ratio"] = df["free_sulfur_dioxide"] / (df["total_sulfur_dioxide"] + 1e-5)
        # 2. 结合态二氧化硫
        out["bound_so2"] = df["total_sulfur_dioxide"] - df["free_sulfur_dioxide"]
        # 3. 挥发酸与固定酸之比（挥发酸过高意味着醋酸败坏）
        out["volatile_to_fixed_acid"] = df["volatile_acidity"] / (df["fixed_acidity"] + 1e-5)
        # 4. 总酸度
        out["total_acidity"] = df["fixed_acidity"] + df["volatile_acidity"]
        # 5. 酒精度与挥发酸比值（核心风味平衡指标：高酒精 + 低挥发酸 = 优质酒）
        out["alcohol_to_volatile"] = df["alcohol"] / (df["volatile_acidity"] + 0.05)
        # 6. 硫酸盐与氯化物比值（矿物感与咸味平衡）
        out["sulphates_to_chlorides"] = df["sulphates"] / (df["chlorides"] + 1e-5)
        # 7. 酒精度与密度比值
        out["alcohol_to_density"] = df["alcohol"] / df["density"]
        return out


def load_same_split():
    """复用与原作业完全一致的数据与 8:2 分层划分"""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        X = df.drop(columns=["quality"]).astype(float)
        y_raw = df["quality"].astype(int)
    else:
        wine = fetch_openml(name="wine-quality-red", version=1, as_frame=True, parser="liac-arff")
        X = wine.data.astype(float)
        y_raw = wine.target.astype(int)

    y = np.where(y_raw.values >= 6, 1, -1)
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def evaluate_model(name, estimator, X_train, y_train, X_test, y_test, cv_score=None, note=""):
    y_tr_pred = estimator.predict(X_train)
    y_te_pred = estimator.predict(X_test)
    rec = {
        "scheme": name,
        "cv_accuracy": round(float(cv_score), 4) if cv_score is not None else None,
        "train_accuracy": round(float(accuracy_score(y_train, y_tr_pred)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_te_pred)), 4),
        "test_precision_pos": round(float(precision_score(y_test, y_te_pred, pos_label=1)), 4),
        "test_recall_pos": round(float(recall_score(y_test, y_te_pred, pos_label=1)), 4),
        "test_f1_pos": round(float(f1_score(y_test, y_te_pred, pos_label=1)), 4),
        "note": note,
    }
    return rec


def main():
    X_train, X_test, y_train, y_test = load_same_split()
    cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    # 打印各特征偏度，解释为什么需要 Yeo-Johnson 变换
    skews = X_train.skew().sort_values(ascending=False)
    print("=" * 78)
    print("原训练集特征偏度（Skewness，绝对值 > 1 表示明显偏态/长尾分布）：")
    print(skews.round(2).to_string())
    print("=" * 78)

    records = []

    # 0. 基线：原作业结果（StandardScaler + 粗网格最优 C=10, gamma=0.1）
    base_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10, gamma=0.1, random_state=RANDOM_STATE)),
    ])
    base_pipe.fit(X_train, y_train)
    records.append(evaluate_model(
        "0. 作业基线 (StandardScaler + 粗网格)",
        base_pipe, X_train, y_train, X_test, y_test,
        cv_score=0.7615,
        note="C=10, gamma=0.1 (5折CV)"
    ))

    # 策略 1：精细化超参数网格搜索（10 折分层 CV，在最优区加密搜索）
    fine_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", random_state=RANDOM_STATE)),
    ])
    fine_grid = {
        "svm__C": [1, 2, 5, 10, 15, 25, 40, 60, 100],
        "svm__gamma": [0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8],
    }
    gs_fine = GridSearchCV(fine_pipe, fine_grid, cv=cv10, scoring="accuracy", n_jobs=-1)
    gs_fine.fit(X_train, y_train)
    p1 = gs_fine.best_params_
    records.append(evaluate_model(
        "1. 精细化网格搜索 (StandardScaler + 10折CV)",
        gs_fine.best_estimator_, X_train, y_train, X_test, y_test,
        cv_score=gs_fine.best_score_,
        note=f"C={p1['svm__C']}, gamma={p1['svm__gamma']}"
    ))

    # 策略 2：偏态分布校正（PowerTransformer Yeo-Johnson 正态化 + 精细调参）
    pt_pipe = Pipeline([
        ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
        ("svm", SVC(kernel="rbf", random_state=RANDOM_STATE)),
    ])
    gs_pt = GridSearchCV(pt_pipe, fine_grid, cv=cv10, scoring="accuracy", n_jobs=-1)
    gs_pt.fit(X_train, y_train)
    p2 = gs_pt.best_params_
    records.append(evaluate_model(
        "2. 偏态分布校正 (Yeo-Johnson + 精细调参)",
        gs_pt.best_estimator_, X_train, y_train, X_test, y_test,
        cv_score=gs_pt.best_score_,
        note=f"C={p2['svm__C']}, gamma={p2['svm__gamma']}"
    ))

    # 策略 3：分位数正态映射（QuantileTransformer 抗极端离群值 + 精细调参）
    qt_pipe = Pipeline([
        ("quantile", QuantileTransformer(output_distribution="normal", n_quantiles=300, random_state=RANDOM_STATE)),
        ("svm", SVC(kernel="rbf", random_state=RANDOM_STATE)),
    ])
    gs_qt = GridSearchCV(qt_pipe, fine_grid, cv=cv10, scoring="accuracy", n_jobs=-1)
    gs_qt.fit(X_train, y_train)
    p3 = gs_qt.best_params_
    records.append(evaluate_model(
        "3. 分位数正态变换 (Quantile-Normal + 精细调参)",
        gs_qt.best_estimator_, X_train, y_train, X_test, y_test,
        cv_score=gs_qt.best_score_,
        note=f"C={p3['svm__C']}, gamma={p3['svm__gamma']}"
    ))

    # 策略 4：领域化学特征工程 + Yeo-Johnson 正态化 + 精细调参
    fe_pipe = Pipeline([
        ("fe", WineChemistryFeatureEngineer()),
        ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
        ("svm", SVC(kernel="rbf", random_state=RANDOM_STATE)),
    ])
    gs_fe = GridSearchCV(fe_pipe, fine_grid, cv=cv10, scoring="accuracy", n_jobs=-1)
    gs_fe.fit(X_train, y_train)
    p4 = gs_fe.best_params_
    records.append(evaluate_model(
        "4. 领域化学特征工程 + Yeo-Johnson + 调参",
        gs_fe.best_estimator_, X_train, y_train, X_test, y_test,
        cv_score=gs_fe.best_score_,
        note=f"18维特征, C={p4['svm__C']}, gamma={p4['svm__gamma']}"
    ))

    # 策略 5：多视角纯 SVM 软投票集成（融合 Standard / Yeo-Johnson / Quantile / 领域特征 4 个异构 RBF-SVM）
    svm_ens = VotingClassifier(
        estimators=[
            ("svm_std", Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(kernel="rbf", C=p1["svm__C"], gamma=p1["svm__gamma"], probability=True, random_state=RANDOM_STATE)),
            ])),
            ("svm_pt", Pipeline([
                ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
                ("svm", SVC(kernel="rbf", C=p2["svm__C"], gamma=p2["svm__gamma"], probability=True, random_state=RANDOM_STATE)),
            ])),
            ("svm_qt", Pipeline([
                ("quantile", QuantileTransformer(output_distribution="normal", n_quantiles=300, random_state=RANDOM_STATE)),
                ("svm", SVC(kernel="rbf", C=p3["svm__C"], gamma=p3["svm__gamma"], probability=True, random_state=RANDOM_STATE)),
            ])),
            ("svm_fe", Pipeline([
                ("fe", WineChemistryFeatureEngineer()),
                ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
                ("svm", SVC(kernel="rbf", C=p4["svm__C"], gamma=p4["svm__gamma"], probability=True, random_state=RANDOM_STATE)),
            ])),
        ],
        voting="soft",
    )
    # 计算集成模型的 10 折 CV 分数
    from sklearn.model_selection import cross_val_score
    ens_cv = cross_val_score(svm_ens, X_train, y_train, cv=cv10, scoring="accuracy", n_jobs=-1).mean()
    svm_ens.fit(X_train, y_train)
    records.append(evaluate_model(
        "5. 多视角 SVM 软投票集成 (4-SVM Ensemble)",
        svm_ens, X_train, y_train, X_test, y_test,
        cv_score=ens_cv,
        note="融合4种特征空间视角的概率预测"
    ))

    # 策略 6：Bagging-SVM（自助采样降低高 γ RBF-SVM 的方差）
    bag_pipe = Pipeline([
        ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
        ("bag_svm", BaggingClassifier(
            estimator=SVC(kernel="rbf", C=p2["svm__C"], gamma=p2["svm__gamma"], random_state=RANDOM_STATE),
            n_estimators=25,
            max_samples=0.85,
            max_features=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    bag_cv = cross_val_score(bag_pipe, X_train, y_train, cv=cv10, scoring="accuracy", n_jobs=-1).mean()
    bag_pipe.fit(X_train, y_train)
    records.append(evaluate_model(
        "6. Bagging-SVM (Yeo-Johnson + 25 个子模型)",
        bag_pipe, X_train, y_train, X_test, y_test,
        cv_score=bag_cv,
        note="Bootstrap 聚合降低边界方差"
    ))

    df_res = pd.DataFrame(records)
    print("\n" + "=" * 78)
    print("SVM 精度优化方案全面对比（严格零泄露，同一份 320 条测试集公平评估）：")
    print("=" * 78)
    print(df_res[["scheme", "cv_accuracy", "test_accuracy", "test_f1_pos", "test_precision_pos", "note"]].to_string(index=False))

    # 绘制对比图 fig6_optimization_comparison.png
    fig, ax = plt.subplots(figsize=(12.2, 5.6))
    y_pos = np.arange(len(records))
    cv_vals = [r["cv_accuracy"] * 100 for r in records]
    te_vals = [r["test_accuracy"] * 100 for r in records]
    f1_vals = [r["test_f1_pos"] * 100 for r in records]

    h = 0.26
    b1 = ax.barh(y_pos + h, cv_vals, height=h, color="#7B8FA1", label="交叉验证准确率 (CV Acc)")
    b2 = ax.barh(y_pos, te_vals, height=h, color="#9B2226", label="独立测试集准确率 (Test Acc)")
    b3 = ax.barh(y_pos - h, f1_vals, height=h, color="#0A9396", label="测试集 F1-Score")

    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.18, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", ha="left", fontsize=8.8, fontweight="bold")

    ax.axvline(x=records[0]["test_accuracy"] * 100, color="#9B2226", linestyle="--", linewidth=1.2, alpha=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["scheme"] for r in records], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(73, 84.5)
    ax.set_xlabel("指标得分 (%)", fontsize=11, fontweight="bold")
    ax.set_title("SVM 精度优化进阶实验对比（严格零数据泄露，同测试集公平评估）", fontsize=12.8, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig6_optimization_comparison.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    out_json = OUTPUT_DIR / "optimization_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"\n[完成] 优化对比图已保存至: {fig_path}")


if __name__ == "__main__":
    main()
