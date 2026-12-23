import fs from "node:fs";
import path from "node:path";
import {
  AlignmentType, Document, Footer, Header, HeadingLevel, Packer, PageNumber,
  Paragraph, ShadingType, Table, TableCell, TableRow, TextRun, WidthType,
  convertInchesToTwip,
} from "docx";

const outputPath = process.argv[2];
if (!outputPath) throw new Error("Usage: node create.js /absolute/path/output.docx");
fs.mkdirSync(path.dirname(outputPath), { recursive: true });

const T = String.raw;
const palette = { dark: "263238", primary: "37474F", light: "78909C", fill: "EEF3F6" };
const font = { ascii: "Times New Roman", hAnsi: "Times New Roman", cs: "Times New Roman", eastAsia: "SimSun" };

const run = (text, options = {}) => new TextRun({ text, font, size: 24, ...options });
const para = (children, options = {}) => new Paragraph({
  spacing: { after: 160, line: 300 }, ...options,
  children: Array.isArray(children) ? children : [children],
});
const bodyPara = (text) => para(run(text), { indent: { firstLine: convertInchesToTwip(0.33) } });
// 公式段落：居中、斜体、等宽风格
const formula = (text) => para(run(text, { italics: true, size: 24 }), {
  alignment: AlignmentType.CENTER, spacing: { before: 80, after: 160 },
});
const h1 = (text) => para(run(text, { bold: true, size: 30, color: palette.dark }), {
  heading: HeadingLevel.HEADING_1, spacing: { before: 300, after: 140 },
});
const h2 = (text) => para(run(text, { bold: true, size: 26, color: palette.primary }), {
  heading: HeadingLevel.HEADING_2, spacing: { before: 220, after: 100 },
});

const cell = (text, options = {}) => new TableCell({
  children: [para(run(text, { size: 22 }), { spacing: { after: 40, line: 280 } })],
  margins: { top: 100, bottom: 100, left: 120, right: 120 },
  ...options,
});
const makeTable = (widths, header, rows) => new Table({
  width: { size: widths.reduce((x, y) => x + y, 0), type: WidthType.DXA },
  columnWidths: widths,
  rows: [
    new TableRow({ children: header.map((t, i) => cell(t, {
      shading: { type: ShadingType.CLEAR, fill: palette.fill },
      width: { size: widths[i], type: WidthType.DXA },
    })) }),
    ...rows.map((r) => new TableRow({ children: r.map((t, i) =>
      cell(t, { width: { size: widths[i], type: WidthType.DXA } })) })),
  ],
});

const title = T`Titanic 逻辑回归建模原理说明`;

const doc = new Document({
  features: { updateFields: false },
  sections: [{
    properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [
      para(run(title, { bold: true, color: palette.primary }), { alignment: AlignmentType.CENTER }),
    ] }) },
    footers: { default: new Footer({ children: [
      para(new TextRun({ children: [PageNumber.CURRENT] }), { alignment: AlignmentType.CENTER }),
    ] }) },
    children: [
      para(run(title, { bold: true, size: 36, color: palette.dark }), {
        heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, spacing: { after: 360 },
      }),

      // ============ 一、模型 ============
      h1(T`一、模型：逻辑回归（Logistic Regression）`),
      bodyPara(T`任务是根据乘客特征预测"是否生还"，属于二分类问题。逻辑回归的思想分两步：先用特征的加权和算一个总分，再把总分压缩成 0~1 之间的概率。`),

      h2(T`1.1 第一步：线性打分`),
      formula(T`z = w₀ + w₁x₁ + w₂x₂ + … + wₙxₙ = X · w`),
      bodyPara(T`其中 x₁…xₙ 是乘客的各项特征（舱位、是否女性、年龄、票价等），w₁…wₙ 是每个特征对应的权重（表示该特征的重要程度和方向），w₀ 是偏置项（整体的基础分数）。代码中通过在特征矩阵最前拼一列 1，把 w₀ 并入向量 w，统一写成矩阵乘法 X @ w。`),

      h2(T`1.2 第二步：sigmoid 压缩为概率`),
      formula(T`p = σ(z) = 1 / (1 + e^(−z))`),
      bodyPara(T`sigmoid 函数把任意实数 z 压缩到 (0, 1) 区间：z 很大时 p 接近 1（基本断定生还），z 很小时 p 接近 0（基本断定遇难），z=0 时 p=0.5（完全拿不准）。输出 p 的物理含义就是"该乘客生还的概率"。代码中 np.clip(z, -500, 500) 只是为了防止 e 的指数溢出，是数值保护，不改变数学结果。`),
      bodyPara(T`最终决策规则：p ≥ 0.5 预测为生还（1），否则预测为遇难（0）。选择 0.5 是因为它是概率的天然中点；本作业没有"宁可错杀不可放过"类的非对称代价，所以不需要调整阈值。`),

      // ============ 二、损失函数 ============
      h1(T`二、损失函数：交叉熵 + L2 正则`),
      formula(T`Loss = −(1/N) · Σᵢ [ yᵢ·ln(pᵢ) + (1−yᵢ)·ln(1−pᵢ) ]  +  λ · Σⱼ wⱼ²`),
      bodyPara(T`第一部分是交叉熵（Cross-Entropy），它的含义是"预测越离谱，惩罚越重"：真实生还（y=1）而模型只给出 p=0.1 时，−ln(0.1)≈2.3，重罚；若给出 p=0.9，−ln(0.9)≈0.1，轻罚。对所有 N 个乘客取平均，得到整体损失。loss 越小，说明权重 w 越好，训练的目标就是让 loss 降到最小。`),
      h2(T`2.1 为什么用交叉熵而不是均方误差（MSE）`),
      bodyPara(T`两个原因：① 数学上，MSE 配合 sigmoid 构成的损失曲面是非凸的，存在多个局部最低点，梯度下降可能卡在半山腰；而交叉熵配合 sigmoid 是凸函数，整个曲面只有一个碗底，梯度下降一定能走到全局最优。② 求导上，交叉熵与 sigmoid 的导数链式相乘后大量抵消，梯度形式非常简洁（见 3.1），计算快且数值稳定。`),
      h2(T`2.2 为什么加 L2 正则项（λ·Σw²）`),
      bodyPara(T`训练集只有 445 条，模型如果死记硬背训练数据（过拟合），在测试集上反而表现差。L2 正则对过大的权重施加惩罚，迫使模型保持"简单平滑"，提升泛化能力。λ=1e-4 是惩罚强度，取较小的值是因为特征不多、过拟合风险有限，只需轻微约束。注意偏置 w₀ 不参与惩罚：偏置只负责整体平移决策边界，不代表模型复杂度，这是惯例做法。`),

      // ============ 三、梯度下降 ============
      h1(T`三、梯度下降：如何找到最优权重 w`),
      h2(T`3.1 梯度公式`),
      formula(T`grad = (1/N) · Xᵀ · (p − y) + 2λ·w`),
      bodyPara(T`梯度是 loss 对每个权重的偏导数组成的向量，指向 loss 上升最快的方向；反方向就是下山方向。更新规则为 w ← w − lr·grad，其中 lr（learning rate，学习率）是步长。上面的梯度公式由 σ 的导数 σ(z)(1−σ(z)) 与交叉熵的导数链式相乘化简而来——代码中 bgd / sgd / mini_batch_gd 三个函数都在用这个公式，唯一区别是每次用多少样本来估计它。`),
      h2(T`3.2 三种梯度下降模式对比`),
      makeTable(
        [1500, 2000, 2600, 2900],
        [T`模式`, T`每次梯度所用样本`, T`特点`, T`loss 曲线形态`],
        [
          [T`BGD 批量梯度下降`, T`全部 445 条`, T`梯度方向准确稳定，学习率可取大（0.5）；但每轮只更新 1 次，收敛慢（500 epoch）`, T`平滑、单调下降，几乎无噪声`],
          [T`SGD 随机梯度下降`, T`随机 1 条`, T`单样本梯度噪声大，学习率必须小（0.02）防震荡；每轮更新 445 次，收敛快（40 epoch）`, T`锯齿状明显抖动，整体趋势仍下降`],
          [T`Mini-batch GD`, T`随机 32 条`, T`批量平均使噪声降低约 32 倍，学习率居中（0.3）；每轮更新约 14 次，速度与稳定性折中（150 epoch）`, T`轻微毛刺，整体平滑下降`],
        ],
      ),
      bodyPara(T`每个 epoch 开始前用固定随机种子打乱样本顺序（rng.permutation），避免样本排列顺序带来的系统性偏差，同时保证结果可复现。`),

      // ============ 四、参数含义汇总 ============
      h1(T`四、所有参数/符号的含义与取值`),
      makeTable(
        [1700, 4300, 3000],
        [T`符号`, T`含义`, T`本作业取值/来源`],
        [
          [T`x（X）`, T`输入特征向量（矩阵）：舱位、是否女性、年龄、SibSp、Parch、票价、家庭规模、是否独行、有无舱位记录、登船港口 one-hot、交互特征等`, T`13 个特征，由清洗后数据构造并做 Z-score 标准化`],
          [T`y`, T`真实标签：1=生还，0=遇难`, T`训练集 Survived 列`],
          [T`w（含 w₀）`, T`模型权重，w₀ 为偏置（截距）。训练的全部目的就是找到最优的 w`, T`初始全 0，由梯度下降迭代更新得到`],
          [T`z`, T`线性打分 z = X·w，未压缩的原始分数`, T`训练中实时计算`],
          [T`p`, T`生还概率 p = σ(z)，取值 (0,1)`, T`≥0.5 判生还`],
          [T`N`, T`参与一次梯度计算的样本数`, T`BGD=445，SGD=1，Mini-batch=32`],
          [T`lr（学习率）`, T`每次更新的步长。太大震荡发散，太小收敛慢`, T`BGD 0.5 / SGD 0.02 / Mini-batch 0.3（批量越小梯度噪声越大，步长必须越小）`],
          [T`epoch`, T`完整遍历一遍训练集称为 1 轮`, T`BGD 500 / SGD 40 / Mini-batch 150（每轮更新次数越多，所需轮数越少）`],
          [T`λ（lambda）`, T`L2 正则强度，控制对大权重的惩罚力度`, T`1e-4，较小值，轻微防过拟合`],
          [T`batch_size`, T`Mini-batch 每批样本数`, T`32，2 的幂是工程惯例，445/32≈14 批每轮`],
          [T`loss`, T`交叉熵损失 + L2 惩罚，衡量当前 w 的好坏`, T`三种方法最终均收敛到约 0.42`],
        ],
      ),

      // ============ 五、为什么 loss 收敛到 0.42 ============
      h1(T`五、为什么 loss 降到约 0.42 就不再下降了`),
      bodyPara(T`三种方法的 loss 曲线最终都停在 0.42 附近，这不是训练不充分，而是收敛到了理论下限，原因有四：`),
      h2(T`5.1 凸优化：0.42 就是全局最低点`),
      bodyPara(T`交叉熵 + L2 对逻辑回归而言是凸函数，整个损失曲面只有唯一一个碗底。三种 GD 路径不同（平滑、抖动、折中），但殊途同归，都走到了同一个碗底——三条曲线终点几乎一致（0.4197 / 0.4221 / 0.4198）正是凸优化理论最直接的实验验证。继续迭代只会围绕该值微小波动，不会再显著下降。`),
      h2(T`5.2 数据本身存在不可消除的不确定性`),
      bodyPara(T`0.42 不为 0，是因为特征信息有限：年龄、舱位、性别无法完全决定生死（同样条件的三等舱男性有人生还有人遇难），对这些"特征相同但结局不同"的乘客，模型最多只能给出 0.3~0.7 之间的中间概率，这部分必然产生不可消除的损失。这是数据的固有噪声（贝叶斯误差），任何模型都无法突破。`),
      h2(T`5.3 loss=0.42 意味着什么`),
      bodyPara(T`按交叉熵换算，e^(−0.42)≈0.66，大致相当于模型对每个乘客平均给出约 0.66 的"正确方向置信度"，对应训练准确率约 82%——这是 Titanic 这类特征有限的小数据集上逻辑回归的正常水平（一般认为 78%~83% 即为良好）。`),
      h2(T`5.4 尾部变平是渐近收敛的正常现象`),
      bodyPara(T`梯度下降越接近最优，梯度本身越小（grad 中的 p−y 趋近于 0），每步更新量随之变小，loss 下降速度自然放缓，曲线呈"先陡后平"的渐近形态。配合 L2 正则把权重拉向 0 的平衡作用，最终进入"下降量小于波动量"的稳定区，曲线看起来就是停在 0.42。`),
    ],
  }],
});

fs.writeFileSync(outputPath, await Packer.toBuffer(doc));
