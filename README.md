# 数据分析方法作业 1：Titanic 数据处理与逻辑回归

本项目完成 Titanic 存活预测，包括污染数据清洗、缺失值处理、特征工程，以及使用 NumPy 手写逻辑回归和三种梯度下降方式。

## 主要内容

- `solution.py`：完整的数据处理、模型训练与预测脚本。
- `titanic_student_*_polluted.csv`：实验提供的污染数据。
- `titanic_student_train_cleaned.csv`：清洗后的训练数据。
- `loss_curves.png`：BGD、SGD、mini-batch GD 的损失曲线。
- `submit.txt`、`submit_sample.txt`：预测结果与格式样例。
- `实验一报告.pdf`：完整实验报告。
- 两份 Word 说明文档：数据清洗依据和逻辑回归建模原理。

## 运行

建议使用 Python 3，并安装 `numpy`、`pandas`、`matplotlib`：

```bash
pip install numpy pandas matplotlib
python solution.py
```

运行前请保持脚本与 CSV 数据位于同一目录。具体实验步骤、参数选择和结果分析以实验报告为准。
