# -*- coding: utf-8 -*-
"""
Titanic 存活预测：数据清洗 + 手写逻辑回归（BGD / SGD / mini-batch GD）
输出:
  1) titanic_student_train_cleaned.csv  清洗后的训练集（与原始同格式）
  2) loss_curves.png                    三种梯度下降模式的 loss 下降曲线
  3) submit.txt                         测试集预测结果（446 行，每行一个类别）
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

TRAIN_PATH = "titanic_student_train_polluted.csv"
TEST_PATH = "titanic_student_test_polluted.csv"

# ----------------------------------------------------------------------
# 1. 数据清洗
# ----------------------------------------------------------------------
def clean_string_fields(df):
    df = df.copy()
    # Sex: 统一大小写与空白，归并同义词
    sex_map = {
        "male": "male", "man": "male", "m": "male",
        "female": "female", "woman": "female", "f": "female",
    }
    df["Sex"] = df["Sex"].astype(str).str.strip().str.lower().map(sex_map)

    # Pclass: First/Second/Third 与数字统一为 1/2/3，其余视为缺失
    pclass_map = {"1": 1, "first": 1, "2": 2, "second": 2, "3": 3, "third": 3}
    df["Pclass"] = df["Pclass"].astype(str).str.strip().str.lower().map(pclass_map)

    # Embarked: 统一大小写/空白/全称，非法值(X等)视为缺失
    emb_map = {"s": "S", "southampton": "S", "c": "C", "cherbourg": "C",
               "q": "Q", "queenstown": "Q"}
    df["Embarked"] = df["Embarked"].astype(str).str.strip().str.lower().map(emb_map)
    return df


def clean_numeric_fields(df):
    df = df.copy()
    # Age: 合理范围 (0, 100]，超出视为缺失
    df.loc[(df["Age"] <= 0) | (df["Age"] > 100), "Age"] = np.nan
    # SibSp / Parch: 合理范围 [0, 10]，超出视为缺失
    for c in ["SibSp", "Parch"]:
        df.loc[(df[c] < 0) | (df[c] > 10), c] = np.nan
    # Fare: 合理范围 [0, 1000]，超出视为缺失
    df.loc[(df["Fare"] < 0) | (df["Fare"] > 1000), "Fare"] = np.nan
    return df


def fill_missing(df, stats=None):
    """用训练集统计量填充缺失值，返回 (df, stats)"""
    df = df.copy()
    if stats is None:
        stats = {
            "Age": df["Age"].median(),
            "SibSp": df["SibSp"].median(),
            "Parch": df["Parch"].median(),
            "Fare": df.groupby("Pclass")["Fare"].median().to_dict(),
            "Pclass": int(df["Pclass"].mode()[0]),
            "Embarked": df["Embarked"].mode()[0],
            "Sex": df["Sex"].mode()[0],
        }
    df["Pclass"] = df["Pclass"].fillna(stats["Pclass"]).astype(int)
    df["Age"] = df["Age"].fillna(stats["Age"])
    df["SibSp"] = df["SibSp"].fillna(stats["SibSp"])
    df["Parch"] = df["Parch"].fillna(stats["Parch"])
    df["Fare"] = df.apply(
        lambda r: stats["Fare"].get(r["Pclass"], np.mean(list(stats["Fare"].values())))
        if pd.isna(r["Fare"]) else r["Fare"], axis=1)
    df["Embarked"] = df["Embarked"].fillna(stats["Embarked"])
    df["Sex"] = df["Sex"].fillna(stats["Sex"])
    return df, stats


def load_and_clean(path, stats=None):
    df = pd.read_csv(path)
    df = clean_string_fields(df)
    df = clean_numeric_fields(df)
    df, stats = fill_missing(df, stats)
    return df, stats


# ----------------------------------------------------------------------
# 2. 特征工程 + 标准化
# ----------------------------------------------------------------------
def build_features(df):
    """构造特征矩阵（含偏置前的原始特征）"""
    X = pd.DataFrame(index=df.index)
    X["Pclass"] = df["Pclass"]
    X["Sex_female"] = (df["Sex"] == "female").astype(float)
    X["Age"] = df["Age"]
    X["SibSp"] = df["SibSp"]
    X["Parch"] = df["Parch"]
    X["Fare"] = df["Fare"]
    X["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    X["IsAlone"] = (X["FamilySize"] == 1).astype(float)
    X["HasCabin"] = df["Cabin"].notna().astype(float)
    # Embarked one-hot（去掉 S 作为基准）
    X["Embarked_C"] = (df["Embarked"] == "C").astype(float)
    X["Embarked_Q"] = (df["Embarked"] == "Q").astype(float)
    # 交互特征
    X["Pclass1_female"] = ((df["Pclass"] == 1) & (df["Sex"] == "female")).astype(float)
    X["Age2"] = (df["Age"] / 100.0) ** 2 * 100  # 缩放到与 Age 同量级
    return X.values.astype(float)


def standardize(X, mean=None, std=None):
    if mean is None:
        mean, std = X.mean(axis=0), X.std(axis=0)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std


# ----------------------------------------------------------------------
# 3. 手写逻辑回归 + 三种梯度下降
# ----------------------------------------------------------------------
# 模型：z = X @ w（线性打分），p = sigmoid(z)（压缩为"存活概率"）
# 决策规则：p >= 0.5 判为生存(1)，否则判为遇难(0)
# 损失函数：交叉熵 + L2 正则
#   Loss = -(1/N) * Σ[ y*log(p) + (1-y)*log(1-p) ] + λ * Σw²
#   选交叉熵而非均方误差的原因：MSE 对逻辑回归是非凸的，易陷局部最优；
#   交叉熵配合 sigmoid 求导后梯度形式干净，且损失曲面为凸，
#   梯度下降可收敛到全局最优。
def sigmoid(z):
    # clip 防止 z 过大/过小时 exp 溢出（数值稳定性处理，不影响数学结果）
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def compute_loss(X, y, w, lam=1e-4):
    """交叉熵损失 + L2 正则项（λ=1e-4，惩罚过大权重防过拟合）"""
    p = sigmoid(X @ w)
    eps = 1e-12  # 防止 log(0)
    ce = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    # L2 只惩罚特征权重 w[1:]，不惩罚偏置 w[0]
    # （偏置只平移决策边界，不代表特征复杂度）
    return ce + lam * np.sum(w[1:] ** 2)  # L2（不偏置项）


# 三种 GD 共用的梯度公式（由 sigmoid 导数与交叉熵导数链式相乘、化简得到）：
#   grad = (1/N) * Xᵀ(p - y) + 2λw
# 三者区别仅在于"每次用多少样本来估计这个梯度"。
def bgd(X, y, lr=0.1, epochs=500, lam=1e-4):
    """批量梯度下降：每次更新用全部 N 个样本计算梯度。
    梯度方向是全体样本的平均方向，稳定无噪声 → 学习率可以取大；
    但每个 epoch 只更新 1 次参数，收敛需要的 epoch 数最多，
    loss 曲线最平滑、单调下降。"""
    w = np.zeros(X.shape[1])
    losses = []
    for _ in range(epochs):
        p = sigmoid(X @ w)                # 全体样本的预测概率
        grad = X.T @ (p - y) / len(y)     # 全体样本的平均梯度
        grad[1:] += 2 * lam * w[1:]       # L2 正则的梯度（不含偏置）
        w -= lr * grad
        losses.append(compute_loss(X, y, w, lam))
    return w, losses


def sgd(X, y, lr=0.05, epochs=30, lam=1e-4, seed=42):
    """随机梯度下降：每次只用 1 个样本计算梯度并立即更新。
    单样本梯度噪声极大（方向常偏离全局最优）→ 学习率必须取小，
    否则 loss 会剧烈震荡；但每个 epoch 更新 N 次参数，
    信息利用频率最高，很少的 epoch 就能收敛，loss 曲线呈锯齿状抖动。"""
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    losses = []
    n = len(y)
    for _ in range(epochs):
        idx = rng.permutation(n)          # 每个 epoch 打乱样本顺序，避免顺序偏差
        for i in idx:
            xi, yi = X[i:i + 1], y[i:i + 1]
            p = sigmoid(xi @ w)
            grad = xi.ravel() * (p - yi).item()  # 单个样本的梯度（N=1 时的上式）
            grad[1:] += 2 * lam * w[1:]
            w -= lr * grad
        losses.append(compute_loss(X, y, w, lam))  # 每个 epoch 记录一次
    return w, losses


def mini_batch_gd(X, y, lr=0.1, epochs=100, batch_size=32, lam=1e-4, seed=42):
    """小批量梯度下降：每次用 batch_size=32 个样本计算梯度，BGD 与 SGD 的折中。
    批量平均使梯度方差比 SGD 小约 32 倍 → loss 曲线只有轻微毛刺、整体平滑；
    每个 epoch 更新 N/32 ≈ 14 次参数 → 收敛速度远快于 BGD。
    学习率介于两者之间。这是实践中的默认选择：
    用很小的精度损失换取数量级的速度提升。"""
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    losses = []
    n = len(y)
    for _ in range(epochs):
        idx = rng.permutation(n)          # 打乱后顺序切批，保证每批随机
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            p = sigmoid(X[b] @ w)
            grad = X[b].T @ (p - y[b]) / len(b)  # 一个 mini-batch 的平均梯度
            grad[1:] += 2 * lam * w[1:]
            w -= lr * grad
        losses.append(compute_loss(X, y, w, lam))
    return w, losses


def accuracy(X, y, w):
    return np.mean((sigmoid(X @ w) >= 0.5).astype(int) == y)


# ----------------------------------------------------------------------
# 4. 主流程
# ----------------------------------------------------------------------
def main():
    train, stats = load_and_clean(TRAIN_PATH)
    test, _ = load_and_clean(TEST_PATH, stats)

    # 输出与原始同格式的清洗后训练表（含 Survived 标签列）
    train.to_csv("titanic_student_train_cleaned.csv", index=False)
    print("已输出 titanic_student_train_cleaned.csv, shape:", train.shape)

    Xtr_raw = build_features(train)
    y = train["Survived"].values.astype(float)
    Xte_raw = build_features(test)

    # 用训练集均值/方差做 Z-score 标准化，测试集复用同一组参数（防数据泄漏）
    Xtr, mean, std = standardize(Xtr_raw)
    Xte, _, _ = standardize(Xte_raw, mean, std)
    # 在最前面拼一列 1，对应偏置项 w0（截距），使 z = X @ w 包含 w0
    Xtr = np.hstack([np.ones((Xtr.shape[0], 1)), Xtr])
    Xte = np.hstack([np.ones((Xte.shape[0], 1)), Xte])

    # 分别用三种梯度下降训练同一逻辑回归模型。
    # 超参数设计原则：
    #   学习率 BGD(0.5) > mini-batch(0.3) > SGD(0.02)
    #   —— 批量越小，梯度噪声越大，学习率必须越小，否则震荡发散；
    #   epoch 数 BGD(500) > mini-batch(150) > SGD(40)
    #   —— 批量越小，每个 epoch 内参数更新次数越多，所需 epoch 越少。
    w_bgd, loss_bgd = bgd(Xtr, y, lr=0.5, epochs=500)
    w_sgd, loss_sgd = sgd(Xtr, y, lr=0.02, epochs=40)
    w_mbgd, loss_mbgd = mini_batch_gd(Xtr, y, lr=0.3, epochs=150, batch_size=32)

    print(f"BGD        训练准确率: {accuracy(Xtr, y, w_bgd):.4f}  最终loss: {loss_bgd[-1]:.4f}")
    print(f"SGD        训练准确率: {accuracy(Xtr, y, w_sgd):.4f}  最终loss: {loss_sgd[-1]:.4f}")
    print(f"mini-batch 训练准确率: {accuracy(Xtr, y, w_mbgd):.4f}  最终loss: {loss_mbgd[-1]:.4f}")

    # loss 曲线
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, losses, title, c in zip(
        axes,
        [loss_bgd, loss_sgd, loss_mbgd],
        ["BGD 批量梯度下降", "SGD 随机梯度下降", "Mini-batch GD 小批量梯度下降"],
        ["#1f77b4", "#d62728", "#2ca02c"],
    ):
        ax.plot(losses, color=c, lw=1.5)
        ax.set_title(title)
        ax.set_xlabel("迭代轮数 (epoch)")
        ax.set_ylabel("Loss (交叉熵)")
        ax.grid(alpha=0.3)
    fig.suptitle("三种梯度下降模式下的 Loss 下降曲线", y=1.03, fontsize=13)
    fig.tight_layout()
    fig.savefig("loss_curves.png", dpi=150, bbox_inches="tight")
    print("已输出 loss_curves.png")

    # 用 mini-batch 模型在测试集做最终预测：
    # 三种方法收敛 loss 几乎相同（凸优化殊途同归），mini-batch 训练准确率与
    # 收敛速度折中最好；按 0.5 阈值把概率转为 0/1 类别。
    pred = (sigmoid(Xte @ w_mbgd) >= 0.5).astype(int)
    assert len(pred) == 446, f"预测行数异常: {len(pred)}"  # 与 submit_sample 行数一致
    with open("submit.txt", "w") as f:
        f.write("\n".join(map(str, pred)) + "\n")
    print("已输出 submit.txt, 生存人数:", int(pred.sum()), "/", len(pred))


if __name__ == "__main__":
    main()
