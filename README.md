# 知衡学习工作台

## 项目简介与功能说明

本项目把资料整理、笔记校验和定向练习组织成一条完整学习链路，并提供五个入口：

代码仓库：https://github.com/chenyuhan-2007/zhiheng-learning-workbench

1. **资料校验与知识树**：同一页提供“个人笔记”和“参考资料”两个上传框。只上传一份时直接生成知识树；两份都上传时自动进入“语义校验 → 人工复核 → 生成知识树”完整链路。
2. **笔记本**：保存每次生成的知识树，以两列大卡片展示《资料标题》、科目、时间与节点数；点击卡片弹窗查看完整知识树，可按需导出带完整内容的中文 PNG 知识树卡片，也可在确认后单独删除错误的知识树而不删除原资料。
3. **智能练习与学习成长**：以选定知识树的节点和原文依据为边界，使用 Qwen-Plus 生成选择题、判断题、填空题和简答题；程序负责判分和统计，答错后由大模型分析根本原因。页面包含错题本、知识点掌握度、错误率曲线、复习后正确率、耗时变化和阶段进步报告。
4. **资料中心**：默认先展示资料库，统一上传、查看、搜索和管理教材、PPT、图片与笔记；同一科目、同一类型且正文相同的资料会自动复用，不再重复入库；删除资料时会同步清理关联知识树、练习题、作答、错题和阶段报告。
5. **人工复核**：集中处理疑似错误、简写遗漏和图片识别问题。

项目综合运用 OCR、规则系统、传统机器学习、深度学习、预训练语言模型、公开中文 NLI 模型和大语言模型，但不是把所有问题都交给大模型：图片文字提取、知识树组织、语义校验、人工复核和程序判分均有独立的本地实现，在线模型只用于智能练习和阶段报告。

## 模型分工

- **通用句对分类模型（校验主模型）**：使用 500 条基础配对、1299 条少数类/同义改写增广和 10 组长文本正误回归样本训练；分组 5 折 macro-F1 为 0.9138，留出测试准确率 0.9006、F1 0.9433，10 组长文本回归样本全部判断正确；最终阈值为 0.55。
- **语义结构规则**：在通用模型之外补充顺序反转、比较方向反转、范围扩大、否定对应、极性翻转和摘录放行，命中高精度结构证据时可直接纠正模型结论。
- **词向量逐词对齐**：队友 12554 句、词表 5497 的大词向量模型只用于展示“最不像的词对”和差异定位，不单独决定对错。
- **BiLSTM＋Attention**：保留为可选辅助模型与消融基线，不再是主校验链路的最终决策者。
- **BGE 中文句向量**：负责知识树整理与候选召回，不替代通用配对模型的查错结论。
- **校验笔记质量分类器**：独立使用队友 500 条口径的 `知识点 / 问题 / 噪声` 模型，先过滤页眉、小标题、提问、表格拼贴和 OCR 噪声。
- **标题质量分类器**：辅助判断候选标题是否像截断半句；只在高中信度时否决。
- **笔记质量分类器**：辅助过滤页码、页眉、Logo 墙和 OCR 碎片；不确定内容继续交给 BGE 与人工。
- **领域 Word2Vec**：配对模型使用 500 句口径小模型，对比解释使用 12554 句口径大模型，两者用途和训练口径分开。

## 项目结构

```text
知衡学习工作台/
├─ app.py                         # 五个主页面与统一工作台
├─ experiment_dashboard.py        # 独立实验看板（端口 8502）
├─ run.bat                        # 启动主应用
├─ run_experiments.bat            # 启动实验看板
├─ requirements.txt               # 依赖
├─ .env.example                   # 环境变量模板（真实 .env 不提交）
├─ studyguard/
│  ├─ ocr.py / layout.py          # OCR、文本框融合、读序与换行合并
│  ├─ knowledge.py / exam_summary.py
│  │                               # 知识候选、题型总结、计算题与残片过滤
│  ├─ embedding_similarity.py     # BGE 同义聚类
│  ├─ semantic.py / pair_model.py # 规则与通用配对模型
│  ├─ deep_semantic.py / roberta_semantic.py
│  │                               # BiLSTM-Attention 与中文 RoBERTa
│  ├─ fusion.py / nli_transformer.py
│  │                               # 公开中文 NLI 与融合判定
│  ├─ semantic_display.py         # 语义差异与红绿定位卡片
│  ├─ practice.py / practice_ui.py# 出题、判分、错题与成长分析
│  ├─ db.py / services.py         # SQLite 与业务服务
│  └─ llm.py                      # Qwen-Plus OpenAI 兼容客户端
├─ data/                          # 训练集、验证集、测试集与样本
├─ artifacts/                     # 训练所得模型产物
├─ results/                       # 指标、逐样本预测与训练历史
├─ tests/                         # 单元测试与页面冒烟测试
└─ scripts/                       # 数据处理、训练与评估脚本
```

## 智能练习与学习成长

在线生成式大模型只在“智能练习与学习成长”页面工作，不会参与 OCR、笔记校验或知识树生成：

- 默认通过 OpenAI 兼容接口连接通义千问 `qwen-plus`；
- 出题请求只包含用户选中的知识节点和原文依据，不发送整库内容；
- 模型必须返回固定 JSON；程序检查知识节点编号、题型、选项、答案和解析；
- BGE、BiLSTM＋Attention 与通用语义模型对“答案＋解析”做二次语义复核，越界或冲突题目不会进入题库；
- 判分、掌握度、覆盖率和趋势曲线全部由程序计算，大模型只解释已有统计结果；
- 每个知识点累计至少 3 次有效作答后，才判断“新掌握、正在遗忘、反复出错”等状态；
- 每次作答均保留原始答案、正确答案、耗时、次数和反馈；错题按“知识节点＋错误类型”合并根本原因，重做正确后移出待订正列表。

配置方式见 `.env.example`。真实 API Key 只保存在本地 `.env`，该文件已加入 `.gitignore`，不会进入源码仓库或交付压缩包。

## 环境变量与密钥

复制 `.env.example` 为 `.env` 后按需配置：

| 变量 | 推荐值 | 说明 |
| --- | --- | --- |
| `LLM_API_BASE` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 阿里云百炼 OpenAI 兼容接口 |
| `LLM_API_KEY` | 空 | 本地填写，禁止提交 |
| `LLM_MODEL` | `qwen-plus` | 在线出题、错因分析与阶段报告 |
| `LLM_TIMEOUT` | `90` | 接口超时秒数 |
| `ENABLE_AUTO_LLM_KNOWLEDGE` | `0` | 默认关闭自动 LLM 知识整理 |
| `ENABLE_KNOWLEDGE_BGE` | `1` | 启用 BGE 中文句向量 |
| `KNOWLEDGE_EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | 本地 BGE 模型 |
| `KNOWLEDGE_EMBEDDING_LOCAL_ONLY` | `0/1` | 1 表示只使用本地缓存 |
| `TAVILY_API_KEY` | 空 | 可选联网搜索，主流程不依赖 |

没有 API Key 时，资料整理、OCR、知识树、语义校验、人工复核、错题本和实验看板均可运行；智能出题与阶段报告会提示未配置。

## OCR 链路

1. 先由 OCR 模型识别原始文本框，找出最密集的正文区域，自动排除手机状态栏和截图黑边。
2. 自动裁出正文后放大，并与原图、对比度/锐度增强等互补识别通道共同识别。
3. 每条文本按归一化坐标匹配，按文本框融合多路结果；漏识别的文本框也会并入。
4. 对最终文本框逐行透视裁正，再用“原行、颜色增强、光照净化”三种输入交给本地文本行识别器二次融合。
5. 优先选择多路一致且置信度高的文字，不同识别结果作为候选保留。
6. 删除低置信度且极短的孤立乱码行，但保留结构明确的低置信度标题。
7. 使用 XY-cut 与两栏/康奈尔版面恢复阅读顺序。
8. 对高精度且无歧义的 STEM 笔迹混淆做受限纠正，例如“事牛→事件”“概牵→概率”“互孕→互斥”。
9. 根据文本框间距、右边界和编号判断续行，把同一自然段中被纸面宽度拆开的句子重新接起来，标题和编号仍独立成行。
10. 在数学上下文内归一化 `AUB→A∪B`、`ANB→A∩B`、`ACB→A⊂B`、`WES→ω∈S`、`PIA→P(A)` 等公式符号。
11. 低置信度和多路分歧内容显示在“OCR 复核提示”中，不自动覆盖原文，也不直接判成笔记错误。

PDF/PPT 课件使用独立的轻量文档模式：优先直接读取文字层；图片页首次 OCR 置信度足够高时只运行一遍，仅低置信度页进入增强。单张手写图片仍使用高精度多路与逐行识别。

手写识别仍然比印刷体困难。当前方案通过模型文本框自动裁剪、多路融合、版面恢复、受限领域纠错和人工复核减少错误；若后续积累足够手写行级真值，可再微调专用手写识别模型。

图片与课堂笔记会保留原始行结构，优先按“章节 → 小节 → 编号主题”提取知识点，再交给 BGE 在同一章节内做同义合并。BGE 不会跨明确章节强行合并节点。

知识树采用保守策略：只按原文已有的标题、编号和层级生成节点。BGE 仅在同一节点内部合并同义重复内容，不再进行第二层主题聚类，也不会自动造分类名。没有明确标题的自由文本保留为一个原文主题。

## 数据集现状

语义数据位于 `data/semantic_pairs.csv`：

- 1111 条教材—笔记句子对；
- 94 个独立知识点组；
- 767 / 169 / 175 划分为训练、验证、测试；
- 287 条来自 16 张云计算手写笔记照片的人工整理知识点组，但训练标签是人工校核后的干净表述，不等同于原始 OCR 错字。

辅助模型位于 `artifacts/title_quality.joblib` 与 `artifacts/note_quality.joblib`，由本地 PPT、资料和语义语料进行保守弱监督训练。弱监督指标只用于稳定性检查，不能当作人工真值准确率。

融合扩充版校验数据位于 `data/build_500/` 与 `data/build_pair/`：

- `pair_500.csv`：500 条原始配对，按事实组划分 `train / dev / test`；
- `pair_extra.csv`：1299 条少数类与同义改写增广；
- `data/rewrite_samples/`：10 组长文本“标准表述—笔记改写”正误回归样本；
- `note_500.csv`：500 条 `知识点 / 问题 / 噪声` 校验前过滤数据；
- `artifacts/wordvec_big.model`：12554 句对比定位词向量；
- `artifacts/pair_clf.joblib`：通用配对最终模型。

## 环境依赖与安装步骤

推荐环境：

- Windows 10/11；
- Python 3.10～3.12；
- 默认 CPU 即可运行；有 NVIDIA GPU 时可使用 PyTorch GPU 版本；
- 首次运行 OCR、BGE 或 NLI 模型时，需要联网下载对应的开源模型文件。

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

如果只需 OCR、知识树和语义校验，可先安装基础依赖；`requirements-embedding.txt` 用于补充 BGE/Word2Vec 相关依赖。首次使用前将 `.env.example` 复制为 `.env`：

```powershell
Copy-Item .env.example .env
```

`LLM_API_KEY` 留空时，本地的 OCR、知识树、语义校验、人工复核和实验看板仍可运行；只有智能出题与阶段报告需要配置密钥。

## 运行教程与使用说明

仓库已附带一份可直接查看的演示数据库 `runtime/studyguard.db`，启动后即可看到示例科目、资料、知识树和练习记录，不需要先手工导入数据。若希望从全新空白数据开始，可先备份并删除该数据库，程序会在首次启动时自动重建演示数据。

### 1. 启动主应用

```powershell
python -m streamlit run app.py
```

打开浏览器进入主应用后，可按以下流程使用：

1. 在“资料校验与知识树”页上传个人笔记和/或参考资料，也可直接粘贴文字；
2. 只上传一份资料时直接生成知识树；同时上传两份资料时，自动进入“语义校验 → 人工复核 → 知识树生成”；
3. 在“人工复核”页确认不一致、一致、遗漏或 OCR 错误；
4. 在“笔记本”页查看和导出知识树卡片；
5. 在“智能练习与学习成长”页选择当前知识树的范围生成练习，并查看错题本和阶段报告；
6. 在“资料中心”页统一管理资料，同一科目、同一类型和相同正文会自动去重。

### 2. 启动独立实验看板

```powershell
python -m streamlit run experiment_dashboard.py --server.port 8502
```

看板会读取 `results/` 中的离线结果，展示最终通用配对模型、OCR 与知识聚类、BiLSTM-Attention、中文 RoBERTa、校验笔记质量模型、阈值扫描和错误案例。

### 3. 复现训练与实验结果

```powershell
python scripts/train_aux_quality.py
python scripts/train_note_quality_validation.py
python scripts/train_pair_universal.py
python scripts/train_deep_semantic.py
python scripts/train_roberta.py
```

训练脚本会更新 `artifacts/` 和 `results/`。实验看板和报告中的指标只读取本地离线结果，不调用外部大模型 API。

也可以直接双击：

- `run.bat`：主应用；
- `run_experiments.bat`：实验看板。

`scripts/train_aux_quality.py` 继续训练 OCR 知识提炼使用的辅助模型；`train_note_quality_validation.py` 和 `train_pair_universal.py` 只更新语义校验链路，不会覆盖 OCR 或知识树模型。

启用智能练习前，在本机 `.env` 配置：

```env
LLM_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_API_KEY=你的百炼API密钥
LLM_MODEL=qwen-plus
LLM_TIMEOUT=90
```

## 测试

```powershell
python -m unittest discover -s tests -v
```

核心测试覆盖：

- 规则语义差异与 BGE 聚类；
- BiLSTM 推理与分组数据防泄漏；
- PPT/PDF 结构化提取；
- 多路 OCR 文本框融合与漏行合并；
- 两栏/Cornell 版面恢复；
- 题库结构校验、语义复核拦截、四种题型判分、错题记录不可覆盖和学习进度样本门限；
- 资料校验与知识树、笔记本、智能练习与学习成长、资料中心和人工复核共五个 Streamlit 页面。

## 实验结果样例展示

训练过程经历规则/TF-IDF 基线、BiLSTM-Attention、中文 RoBERTa、扩增配对数据和最终公开中文 NLI 融合等多次迭代。`experiment_dashboard.py` 会读取 `results/` 下的最新文件并展示：

- 通用配对模型的分组五折、测试准确率、F1、阈值扫描和长文本回归；
- BiLSTM-Attention 与 RoBERTa 每一轮训练 loss 和 dev F1；
- 校验笔记质量模型指标；
- 数据集分布、混淆矩阵、逐样本错误案例；
- 复现命令与模型配置。

主要结果示例：

| 模型 | 测试准确率 | 测试 F1 |
| --- | ---: | ---: |
| 通用配对模型（最终融合主模型） | 0.9006 | 0.9433 |
| BiLSTM-Attention | 0.8857 | 0.8876 |
| TF-IDF+LR | 0.8171 | 0.8333 |
| 中文 RoBERTa | 0.6800 | 0.7113 |

其他实验记录：

| 环节 | 数据规模 | 结果 |
| --- | --- | --- |
| 手写照片 OCR | 16 张照片、512 条候选文本行 | 加权平均置信度 0.6427，447 条低置信度行进入复核 |
| 通用配对模型（最终主模型） | 500 基础 + 1299 增广 + 10 长文本 = 1809 条 | 分组五折 macro-F1 0.9138 ± 0.0195；测试准确率 0.9006、F1 0.9433 |
| 校验笔记质量模型 | 500 条三分类（知识点/问题/噪声） | 测试准确率 0.9254、macro-F1 0.8602 |
| BGE 知识聚类 | `BAAI/bge-small-zh-v1.5` | 同义合并阈值 0.70，主题聚类阈值 0.55，章节内合并 |
| Word2Vec 词向量 | 96 维、窗口 5、12 轮 | 2006 句配对特征小模型与 12554 句差异定位大模型 |

## 模型文件与隐私说明

为保证代码仓库可公开访问且不包含敏感信息，本仓库不提交以下内容：

- `.env`、API Key、访问令牌等运行密钥；
- `runtime/` 下的临时上传文件、转换缓存和日志（仅保留不含密钥的演示数据库 `runtime/studyguard.db`）；
- `data/handwritten_notes/raw/` 中的个人手写照片原图，仅保留 OCR 统计记录和说明；
- 体积较大的预训练模型权重 `artifacts/nli_structbert/pytorch_model.bin` 和 `artifacts/roberta_semantic/model.safetensors`。

本地运行时，将公开模型 `iic/nlp_structbert_nli_chinese-base` 的权重和配置文件放入 `artifacts/nli_structbert/`，或运行 `scripts/train_roberta.py` 重新生成 RoBERTa 微调权重。缺少这些权重时，系统会自动退回规则、配对模型和其他可用特征，不影响主界面启动与离线看板查看。
