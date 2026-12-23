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
const h1 = (text) => para(run(text, { bold: true, size: 30, color: palette.dark }), {
  heading: HeadingLevel.HEADING_1, spacing: { before: 300, after: 140 },
});
const h2 = (text) => para(run(text, { bold: true, size: 26, color: palette.primary }), {
  heading: HeadingLevel.HEADING_2, spacing: { before: 220, after: 100 },
});

// 表格：三列 = 变量 / 污染情况与清洗依据 / 清洗方法
const widths = [1500, 4100, 3400];
const cell = (text, options = {}) => new TableCell({
  children: [para(run(text, { size: 22 }), { spacing: { after: 40, line: 280 } })],
  margins: { top: 100, bottom: 100, left: 120, right: 120 },
  ...options,
});
const headerCell = (text, i) => cell(text, {
  shading: { type: ShadingType.CLEAR, fill: palette.fill },
  width: { size: widths[i], type: WidthType.DXA },
});
const row = (a, b, c) => new TableRow({ children: [
  cell(a, { width: { size: widths[0], type: WidthType.DXA } }),
  cell(b, { width: { size: widths[1], type: WidthType.DXA } }),
  cell(c, { width: { size: widths[2], type: WidthType.DXA } }),
]});

const table = new Table({
  width: { size: widths.reduce((x, y) => x + y, 0), type: WidthType.DXA },
  columnWidths: widths,
  rows: [
    new TableRow({ children: [headerCell("变量", 0), headerCell("污染情况与清洗依据", 1), headerCell("清洗方法", 2)] }),
    row(T`Survived（标签）`,
      T`探查仅含 0/1 两类，无缺失、无非法取值，属于干净字段。`,
      T`不处理，直接作为逻辑回归的监督标签 y。`),
    row(T`Pclass（舱位等级）`,
      T`同一含义多种写法：数字 1/2/3 与文本 First/Third 混用；还出现 0、4 两种真实数据中不可能存在的舱位，判定为污染占位值。`,
      T`统一 strip、转小写后映射为整数 1/2/3；0、4 等非法值视为缺失，用训练集众数（3 等舱）填充。`),
    row(T`Sex（性别）`,
      T`存在 10 种写法（male / " male " / MALE / man / M / female / F / woman 等），属于大小写、首尾空白、同义词三类格式污染；语义上只有男/女两类。`,
      T`统一去空白、转小写，同义词映射（man/M→male，woman/F→female）为 male/female 两类，建模时编码为 0/1。`),
    row(T`Age（年龄）`,
      T`存在 -5、999 等值：年龄不可能 ≤0，1912 年乘客也不可能 >100 岁，属于典型脏数据占位值；另有约 90 条空缺（NaN）。`,
      T`合理范围限定 (0, 100]，越界一律视为缺失；所有缺失值用训练集中位数填充（年龄分布右偏，中位数比均值稳健，且不受刚剔除的极值影响）。`),
    row(T`SibSp（兄弟姐妹/配偶数）`,
      T`出现 -1、20、99。负数必为污染；20、99 远超真实家庭规模，与 Age=999、Fare=9999 同款占位符手法。训练集中 5、8 等较大值是多子女移民家庭的真实情况，保留。`,
      T`合理范围限定 [0, 10]，越界视为缺失；缺失值用训练集中位数（0）填充。`),
    row(T`Parch（父母/子女数）`,
      T`出现 -1、20、99，依据同 SibSp；取值为 5、6 的样本有多条且与合理的年龄、票价共存，属于真实大家庭，保留。`,
      T`合理范围限定 [0, 10]，越界视为缺失；缺失值用训练集中位数（0）填充。`),
    row(T`Fare（票价）`,
      T`出现负值（-1、-10）与 9999：票价不可能为负；9999 为明显异常占位值。票价与舱位等级强相关，头等舱均价远高于三等舱。`,
      T`合理范围限定 [0, 1000]，越界视为缺失；缺失值按 Pclass 分组中位数填充（比全局中位数更接近真实票价）。`),
    row(T`Cabin（舱位号）`,
      T`约 78% 缺失（346/445），缺失率过高，直接填充或 one-hot 均不可行；但"是否有舱位记录"本身携带信息（有舱位记录的多为高等级舱乘客）。`,
      T`不直接填充，提取为二值特征 HasCabin（有记录=1，缺失=0）。`),
    row(T`Embarked（登船港口）`,
      T`出现大小写/空白变体（s、" S "）与全称（Southampton、Cherbourg、Queenstown），另有非法值 X 和少量空缺；语义上只有 S/C/Q 三个真实港口。`,
      T`统一 strip、转小写后映射（southampton→S 等）；X 与空值视为缺失，用训练集众数（S）填充；建模时做 one-hot（以 S 为基准）。`),
  ],
});

const title = T`Titanic 数据清洗依据与方法说明`;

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

      h1(T`一、总体清洗思路`),
      bodyPara(T`清洗前先对训练集与测试集做逐字段探查（唯一值统计 + 数值范围 describe），将污染归纳为三类，再针对性处理：`),
      bodyPara(T`① 格式污染：同一含义多种写法（大小写、空白、同义词、全称缩写混用），出现在 Sex、Pclass、Embarked 字段；`),
      bodyPara(T`② 数值异常：超出业务合理范围的占位值（如 Age=999、Fare=-10、SibSp=99），依据领域常识与数据自身分布判定；`),
      bodyPara(T`③ 缺失值：按字段语义选择填充策略（中位数、分组中位数、众数），且测试集一律复用训练集的统计量，避免数据泄漏。`),
      bodyPara(T`清洗后的训练表输出为 titanic_student_train_cleaned.csv，字段与原始 titanic_student_train_polluted.csv 完全一致（每行一位乘客，横向为各特征）。`),

      h1(T`二、各变量清洗依据与方法`),
      table,

      h1(T`三、几点补充说明`),
      h2(T`3.1 为什么 SibSp/Parch 的上界定为 10 而不是 4 或 5`),
      bodyPara(T`训练集中 Parch=5、6 和 SibSp=5、8 的样本有多条，且这些样本的年龄、票价等字段均合理，属于 1912 年移民潮中真实存在的多子女大家庭；而 -1、20、99 明显是占位符式污染。把上界定为 10 既能覆盖真实大家庭，又能稳妥拦截所有占位值。若按现代小家庭直觉把上界设为 3 或 4，反而会把真实乘客误判为噪声。`),
      h2(T`3.2 为什么缺失值不统一用均值填充`),
      bodyPara(T`Age、Fare 为右偏分布，均值会被高价票、高龄乘客拉高，中位数更稳健；Fare 与 Pclass 强相关，用按 Pclass 分组的中位数比全局中位数更接近真实值；SibSp、Parch 是离散计数变量，众数/中位数（0）最符合"大多数乘客独行"的实际；离散类别字段（Pclass、Embarked）用众数填充。`),
      h2(T`3.3 防止数据泄漏`),
      bodyPara(T`所有填充统计量（中位数、分组中位数、众数）以及后续标准化的均值、标准差都只在训练集上计算，测试集复用同一组参数做变换，保证模型评估与预测流程的规范性。`),
    ],
  }],
});

fs.writeFileSync(outputPath, await Packer.toBuffer(doc));
