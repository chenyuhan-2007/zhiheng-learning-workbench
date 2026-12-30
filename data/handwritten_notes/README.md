# 云计算手写笔记数据集

本目录保存用户提供的手写云计算笔记照片及其OCR中间产物。

## 目录

- `raw/`：去重后的16张原始手写照片，按内容编号保存为`page_01.jpg`至`page_16.jpg`；
- `ocr/`：RapidOCR生成的逐页文本、文本框置信度和待校对模板；
- `ocr/ocr_pages.csv`：每页OCR行数和平均置信度；
- `ocr/annotation_template.csv`：人工校对与标注模板。

## OCR情况

16张照片共生成404条候选文本行，但手写OCR平均置信度约为0.60到0.70，许多专有名词和公式存在识别错误。因此OCR文本不能直接作为最终训练标签。

## 训练数据来源

人工阅读照片后整理了30个清晰、可核实的云计算知识点组，放入`studyguard/handwritten_dataset.py`。每组包含：

- 1条标准陈述；
- 2条语义一致改写；
- 3条带明确差异类型的错误表述。

经过与现有数据相同的组内保守扩增，共产生287条手写笔记来源样本。在`semantic_pairs.csv`中可通过以下信息识别：

- `group_id`以`hw`开头；
- `augmentation`以`手写笔记-`开头。

手写来源样本会按知识点组整体进入训练、验证或测试划分，避免同义改写泄漏。

## 重新OCR

```powershell
python scripts/ocr_handwritten_notes.py
```

OCR结果用于资料留存和错误分析；最终训练标签以人工整理结果为准。
