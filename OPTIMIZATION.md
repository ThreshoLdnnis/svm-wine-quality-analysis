# 🚀 拓展进阶实验：SVM 精度优化（77.19% → 80.63%）

> **说明**：本模块为原作业（`svm_wine_quality.py`）之外的**独立拓展加分实验**，完全保留原有基准代码、图表与报告不做修改。  
> **严格公平性保证**：复用与原作业完全一致的 8:2 分层划分（`random_state=42, stratify=y`，1,279 训练 / 320 测试）；所有预处理、特征构造与超参数调优全部封装在 `sklearn.pipeline.Pipeline` 中，**仅依据训练集交叉验证（10 折分层 CV）选优**，杜绝任何测试集信息泄露（Zero Data Leakage）。

---

## 一、误差与数据分布诊断

在原作业基线模型（`StandardScaler` + 粗网格 RBF-SVM，测试集准确率 **77.19%**、F1 **77.81%**）基础上，我们首先统计了训练集 11 维原始特征的**偏度（Skewness）**：

| 特征名称 | 偏度 (Skewness) | 分布形态诊断 |
| :--- | :---: | :--- |
| `chlorides`（氯化物） | **5.64** | 极度右偏长尾 + 极端离群值 |
| `residual_sugar`（残糖） | **4.50** | 极度右偏长尾 + 极端离群值 |
| `sulphates`（硫酸盐） | **2.24** | 显著右偏 |
| `total_sulfur_dioxide`（总二氧化硫） | **1.62** | 明显右偏 |
| `free_sulfur_dioxide`（游离二氧化硫） | **1.19** | 明显右偏 |
| `fixed_acidity` / `alcohol` / `volatile_acidity` | 0.72 ~ 0.95 | 轻中度偏态 |
| `citric_acid` / `pH` / `density` | 0.06 ~ 0.27 | 近似对称 |

**核心瓶颈洞察**：
1. `StandardScaler` 仅做线性平移与缩放，无法消除严重长尾偏态；极端离群点会拉大方差，导致主体样本被压缩在狭窄区间，削弱 RBF 高斯核 $K(x, z) = \exp(-\gamma \|x-z\|^2)$ 对样本间欧氏距离的分辨能力。
2. 红酒品质往往取决于理化指标之间的**平衡比例**（例如“高酒精度 + 低挥发酸”或“游离二氧化硫占比”），在小样本（1,279 条）高维核空间中，显式构造符合酿酒化学机理的比值特征可显著降低学习难度。

---

## 二、6 组优化方案实测结果对比

运行脚本 `python svm_optimization_demo.py`，在同一份 320 条测试集上获得如下对比结果（原始数据见 `outputs/optimization_results.json`）：

| 优化方案 | 交叉验证准确率 (CV) | 独立测试集准确率 | 测试集 F1-Score | 优质酒精确率 (Precision) | 关键配置 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **0. 作业基线（原结果）** | 76.15% | 77.19% | 77.81% | 81.01% | `StandardScaler` + 粗网格 ($C=10, \gamma=0.1$) |
| 1. 精细化网格搜索 | 77.10% | 75.62% | 77.46% | 76.57% | `StandardScaler` + 10 折 CV ($C=1, \gamma=0.5$) |
| 2. 偏态分布校正 | 77.48% | 77.50% | 80.43% | 75.13% | `Yeo-Johnson` 正态化 ($C=1, \gamma=0.8$) |
| 3. 分位数正态变换 | 77.56% | 77.50% | 78.95% | 78.95% | `Quantile-Normal` ($C=2, \gamma=0.3$) |
| **4. 领域化学特征 + 偏态校正（单 SVM）** | **78.97% (+2.82%)** | **80.31% (+3.12%)** | **81.84% (+4.03%)** | 80.68% | **18 维特征 + Yeo-Johnson ($C=2, \gamma=0.3$)** |
| **5. 多视角纯 SVM 软投票集成** | **78.74% (+2.59%)** | **80.63% (+3.44%)** | **82.08% (+4.27%)** | **81.14%** | 融合 4 种特征空间的 RBF-SVM 概率预测 |
| 6. Bagging-SVM（25 子模型） | 76.23% | 76.56% | 79.67% | 74.24% | Bootstrap 采样 85% |

![SVM精度优化对比](outputs/fig6_optimization_comparison.png)

---

## 三、深度原理解析（含正反两面验证）

### 1. 仅做精细网格搜索（方案 1）为何反降？
在原始偏态特征上加密网格，10 折 CV 仅微升至 77.10%，而测试集反而降至 75.62%。这印证了机器学习中的经典规律：**特征质量决定了泛化上限，在劣质/偏态特征空间里过度精调超参数容易对验证集过拟合。**

### 2. 偏态分布校正（方案 2 & 3）如何帮助 RBF 核？
使用 `PowerTransformer(method='yeo-johnson', standardize=True)` 或 `QuantileTransformer(output_distribution='normal')` 将长尾特征单调映射为近似标准正态分布后，RBF 核的欧氏距离度量更加均匀合理，10 折 CV 稳步提升至 **77.48% ~ 77.56%**，测试集 F1-Score 跃升至 **80.43%**。

### 3. 酿酒化学领域特征工程（方案 4）如何让单模型突破 80%？
我们在 `WineChemistryFeatureEngineer` 中无监督构造了 7 个符合酿酒化学机理的比值/差值特征（总计 18 维）：
- `free_so2_ratio` = `free_sulfur_dioxide / (total_sulfur_dioxide + 1e-5)`：游离二氧化硫占比（决定有效保鲜抗氧化能力）；
- `bound_so2` = `total_sulfur_dioxide - free_sulfur_dioxide`：结合态二氧化硫含量；
- `volatile_to_fixed_acid` = `volatile_acidity / (fixed_acidity + 1e-5)`：挥发酸与固定酸比值（衡量是否发酸败坏）；
- `total_acidity` = `fixed_acidity + volatile_acidity`：总酸度；
- `alcohol_to_volatile` = `alcohol / (volatile_acidity + 0.05)`：核心品质平衡指标（高酒精 + 低挥发酸）；
- `sulphates_to_chlorides` = `sulphates / (chlorides + 1e-5)`：硫酸盐与氯化物平衡；
- `alcohol_to_density` = `alcohol / density`：酒精度与密度比值。

配合 `Yeo-Johnson` 正态化后，**单个 RBF-SVM** 即将 10 折 CV 推高至 **78.97%**，独立测试集准确率突破 80% 达到 **80.31%（+3.12%）**，F1 达到 **81.84%（+4.03%）**！

### 4. 多视角纯 SVM 软投票集成（方案 5）vs Bagging-SVM（方案 6）
- **Bagging-SVM（方案 6）** 每次仅采样 85% 训练样本，在小数据集上丢失了关键支持向量信息，因此表现反而下滑（76.56%）；
- **多视角纯 SVM 软投票集成（方案 5）** 保留 100% 训练样本，同时融合 `StandardScaler`、`Yeo-Johnson`、`Quantile-Normal` 与 `领域特征 + Yeo-Johnson` 四个异构特征空间的 RBF-SVM 概率预测，以特征视角多样性降低边界方差，将独立测试集准确率提升至 **80.63%（+3.44%）**，F1-Score 达 **82.08%（+4.27%）**，优质酒精确率达 **81.14%**。

---

## 四、一键复现命令

```bash
python svm_optimization_demo.py
```

运行后将在终端输出特征偏度分析与 6 组方案对比表，并更新 `outputs/fig6_optimization_comparison.png` 与 `outputs/optimization_results.json`。
