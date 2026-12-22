# AGENTS.md · jsxst 项目工作指引

本文件面向在本目录工作的 AI Agent。**先读 `README.md`，再读本文件；其余文档按需渐进打开，不要一次性全读。**

## 1. 项目一句话

`project/jsxst` 是「题目入库」的前置切题模块：输入原始试卷图片列表（一个 Task = 一份试卷），输出每道题的分片坐标（`fragments[].bbox`，整页像素坐标）。当前是本地 RapidOCR + 规则原型（v6），**不调用任何 LLM 做切题**。

## 2. 渐进式文档路由

| 任务 | 先读 | 需要时再读 |
|---|---|---|
| 了解项目现状 / 接手 | `README.md` | `results/RND_PROCESS.md` |
| 复现或跑某轮实验 | `scripts/README.md` | 该轮 `results/A1-0x/report.md` |
| 处理数据/划分数据集 | `datasets/README.md` | 对应 `dataset.json`、`manifest.json` |
| 修 Bad Case / 查历史问题 | `results/bad_cases/README.md` | `data/bad_cases/library.json`、该轮 `bad_cases.json` |
| 找数据文件含义 | `data/README.md` | — |
| 服务化 / 接口 | `service/README.md` | — |

## 3. 硬约束（不得违反）

1. **归档只读**：`interview/a1_ocr/`、各轮已落盘的 `data/A1-0x/`、`results/A1-0x/` 不改写；新实验另开编号目录（下一个从 `A1-09` 起）。
2. **数据守恒**：**推理阶段只读原始图片**，不得打开参考标注（`manifest.json` 的 bboxes/question_ids/kinds、`reference.json` 等）；标注只能在评估阶段使用。测试集推理只允许读取 Task 分组与图片文件列表。
3. **先冻结再测试**：测试前把算法脚本复制到 `scripts/<ID>/frozen/` 并记录 sha256（写入 `freeze.json`）；冻结文件不可修改；首次测试结果永久保留。
4. **独立测试集不调参**：未参与过优化的数据才能当独立测试；一旦用它暴露问题并修复，它就降级为回归集，需在报告中写明。electronic_v2 目前仅首测，若之后用它改进，同样转回归。
5. **三套口径并存**：程序原始分不可被覆盖；LLM-as-judge 复核、人工终裁分别记录；报告同时给出。
6. **验收标准**（2026-12-18 用户冻结）：题目正确率 ≥99%、Task 完全正确率 ≥90%、额外错误题 0；程序判定：题号+同号出现序配对，片数/页序一致，墨迹缺/多 ≤30px（`INK_PX_TOL`）。
7. **坏例必归档**：每个新问题类型补进 `results/bad_cases/README.md` 与 `data/bad_cases/library.json`（由 `scripts/bad_case_library/build_library.py` 生成）；已解决类型也保留；**每类最多 3 个代表案例**；禁止删除历史类型。
8. **不做单卷特判**：规则以字号/栏宽/页高等相对量表达；不能在代码里按试卷 ID、坐标硬编码。针对单卷的“修复”只能作为待复核假设。
9. **模型与密钥**：本模块默认不调 LLM；若用户明确要求调用，只允许上级 `AGENTS.md` 授权的 `qwen3.8-flash`（`https://maas.qianwenaiapi.com/compatible-mode/v1`）与 `deepseek-flash`（`https://api.deepseek.com`）；严禁把密钥写入文件/日志/回复；严禁换模型或跨服务复用。
10. **OCR 不动**：RapidOCR 模型与 CPU 环境保持现状（`RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)`）；若要换后端/GPU 先请示并单独验证。

## 4. 环境与运行

- Python（已装 RapidOCR/pyarrow/cv2 等）：`C:/workspace/interview/____offerGiveMe/interview/a1_ocr/.venv/Scripts/python.exe`
- 工作目录：`C:/workspace/interview/____offerGiveMe/project/jsxst/scripts/<ID>/`
- 常用命令：

```bash
# V1 dev 回归 + test
python run_a1_06.py --split dev && python evaluate_a1_06.py --split dev
python run_a1_06.py --split test && python evaluate_a1_06.py --split test

# electronic_v2 首测（已跑）
python A1-08/run_a1_08.py --tag cold
python A1-08/evaluate_a1_08.py --tag cold

# 重建 Bad Case 类型库
python bad_case_library/build_library.py
```

- OCR 结果按「输入图像 PNG 字节的 sha256」缓存在各轮 `data/A1-0x/ocr_cache/`；复跑会命中缓存，耗时不代表冷启动。

## 5. 新实验标准目录（必遵循）

```
scripts/A1-0x/   split_images_vN.py（算法）、run_a1_0x.py、evaluate_a1_0x.py、build_report_a1_0x.py、frozen/
data/A1-0x/      input/、predictions.json、reference.json、comparison.json、bad_cases.json、ocr_cache/、crops/
results/A1-0x/   report.md、index.html（可选）、sha256.json
```

流程：
1. 冻结算法副本与 sha256；
2. 仅用原图推理 → `predictions.json`（含 `questions`、`anomalies`、`seconds`）；
3. 评估阶段读参考标注 → `reference.json`、`comparison.json`、`bad_cases.json`；
4. 写 `report.md`；更新 `results/README.md`、必要时更新 `README.md` 状态与 `results/RND_PROCESS.md`；
5. 新类型追加进 Bad Case 库（≤3 例/类）并重跑 `build_library.py`；
6. 记录产物哈希（`sha256.json`）。

## 6. 测试/实验结果 HTML 汇报格式（2026-12-19 用户要求，统一遵守）

适用：`results/<ID>/*report*.html`（A1-24 起）。参考实现：`scripts/A1-24/build_test_t06_t20_report.py`。

**结构（自上而下）**

1. 标题 + 方案一句话 + 资源链接（predictions / comparison / flags / judge / reference_source / 建库报告 / 同批其他报告）；
2. 指标卡：题通过（规则+judge）/ Task 全通过 / 规则 0 容差自动通过 / 进入 judge 的 flag 数 / judge pass·fail / 批次或全集合计；
3. 逐 Task 结果表（Task / 参考题 / 预测题 / 参考片 / 预测片 / 规则通过 / flag / judge pass·fail / 合计；未全通过的行红底）；
4. 跨批次或全集合计表（有则给）；
5. 规则 flag → judge 明细表（Case / 规则 flag / miss·extra / judge / category / conf / reason / 证据锚点）；
6. 未通过项归因（按根因分组，给代表案例与证据锚点）+ judge 待人工终裁项（判 pass 但按 0 容差口径可疑者），并同时写出改判后的分数；
7. 逐案证据卡（每个 flag 一条，`id="{caseId}"` 锚点，明细表可跳转）；
8. 运行记录（各阶段配置 / 耗时 / 调用 / tokens / 结果）。

**证据展示（硬要求）**

- **ref 与 pred 合并成一张对比图**：左 = 参考（标准，绿条），右 = 预测（交付，红条）；不再单独放 ref / pred 链接或两张图。
- **取消 overview 和 zoom**：不放图、不放链接。
- 每个 flag 案例都要有 **两份 OCR 视图**（各配图 + 表，均在原页相关 ROI 上绘制，ROI 由参考∪预测片段外扩 60px 决定；**都只画自身框，不叠加参考框、预测框等任何标注**）：
  1. **原始 OCR（模型直接返回，未做任何后处理）**（2026-12-20 用户要求）：来源 `ocr_qwen35/t{n}_p{p}_loc.json` 的 `lines[].bbox_px/text`；青绿框，标签 `Lxx`=行号；表：行号 / bbox / OCR 文本（模型原始输出）。不含残余墨迹块、跨栏尾合并、家具清理、吸附、line_merge 等任何处理。
  2. **后处理后的候选块**（`candidates/t{n}/blocks.json`）：文字块蓝 / 图示块紫 / IGN 灰，标签 `Bxx→Qn` 或 `IGN`；表：块 ID / 类型 / 页·列 / bbox / 归属（Qn 或 IGN）/ OCR 文本；属于本题（Qn）的块高亮。
  - 原要求（2026-12-20）：“OCR 分块图只看分块本身、不叠加参考/预测框” 对以上两份视图都适用；两份视图要同时给出（先原始 OCR，再后处理候选块）。
- **归因要有代码证据**：写归因时必须指明具体步骤/函数/阈值/坐标，区分 `build_page` 的残余墨迹小块吸附、残余墨迹图示块、`line_merge`、`merge_cross_column_text_tails`、`split_absorb_furniture`、`snap_blocks_to_ink` 等不同子步骤，禁止混称（2026-12-20 用户纠错：T8-Q13 实为残余墨迹小块吸附，不是 snap）；能复现时要给出“关掉某步骤后结果不变/变化”的验证结论。
- **候选块阶段现行规则（2026-12-20 起，A1-25 rev2）**：已去掉 `line_merge` 和 `build_page` 的“残余墨迹小块吸附到最近 OCR 行”；每条 OCR 行独立成文字块，所有残余墨迹连通域独立成 figure 小块，**归属一律交 VLM 分组判断（或 IGN），不用规则判归属**。写报告/归因时不要把这两条旧规则当成现行流程；用户的设计原则：小块的归属应该是 VLM as judge，规则合并/吸附产生的错误会传播到后续题目。
- **逐案四栏汇报——全部用图给（2026-12-20 A1-26 起，用户要求，统一遵守）**：每个 flag 案例做成 **2×2 网格，四格各是一张带标题条的图片**（不要用文字表格列 bbox/judge 明细；文字只保留 case 标题 + 一句 judge reason：
  1. **标准标注结果**（左上）：参考裁图，绿框=本题参考片段；
  2. **规则结果**（右上）：原页 ROI，绿框=参考片段、红框=预测片段，蓝像素=漏墨（参考有/预测无，用 gray&lt;170 同一口径逐像素算），橙像素=多墨（预测有/参考无），标题条写 `flag reasons · miss Xpx · extra Ypx`；
  3. **VLM 结果**（左下）：预测交付裁图，红框=本题预测片段；漏题时占位图写明“VLM 分组未输出该题号”；
  4. **分析结果**（右下）：CC/OCR 候选块 + 规则聚合 + VLM 归属视图（只画候选块自身框，蓝=文本/公式行块，紫=图示/长线块，灰=IGN，标签 Bxx→Qn/IGN；不叠加参考/预测框），用于看图归因。
  参考实现：`scripts/A1-26/build_report.py`（无 OCR 的 CC 方案）。
- **无 OCR / CC 方案视图说明（2026-12-20）**：若候选块由连通域分析直接生成（如 A1-26），不存在“原始 OCR”可画——仅保留一份“候选块 + 规则聚合 + VLM 归属”视图（同上配色 + 块表：块 ID / 类型 / 页·列 / bbox / 归属 / ink），不要伪造 OCR 行；有 OCR 的方案仍按上条同时给“原始 OCR”+“后处理候选块”两份视图。
- **LLM-as-judge 业务口径 v2（2026-12-20 用户确认，A1-26 起，硬约束）**：判 fail 只允许三类——A `truncation`（切掉笔画/符号/上标等导致残缺）、B `missing_element`（题干/选项/公式/配图整块缺失）、C 大量多余内容或直接多出整张图/整个题/大题标题/大片空白；**允许少量多余或噪点**（页边墨点、细线/分隔线、邻题答题横线碎片、参考框带入邻题、预测更紧但完整、1–2 行抗锯齿差）→ 判 **pass**。口径文件 `scripts/A1-26/prompt_judge_v2.txt`；报告里规则 0 容差分与 judge(v2) 业务分分开写，合计=规则通过+judge pass。业务汇报一律按 v2 口径，不再用旧的 0 容差业务口径。
- **A1-27 起主线（2026-12-20）：OCR + VLM（A1-25 rev2）+ 扩框策略 + judge v2**：放弃 A1-26 的纯连通域方案，回到 OCR 行块 + VLM 归属；扩框在后处理阶段（`scripts/A1-27/postprocess_expand.py`）：每片段 bbox = 归属块并集 + PAD，再按页中位文字行高向外扩 `EX=max(10, round(0.45*font))`、`EY=max(14, round(1.5*font))`（用于纳入 OCR 没框到的公式/上标墨迹，如 T8-Q5 的 y² 指数上沿、T17-Q14 的 B78/B85 花括号公式残块）；涂白非法墨迹时，残余 figure 块墨迹连通域**完全落在扩框 bbox 内**则保留，邻题文字块仍涂白。注意 strict0 规则是在原页按 bbox **矩形**比墨迹（非交付裁图），扩框后矩形覆盖邻行墨迹 → strict0 flag 虚高、必须并列 judge v2 业务分（A1-27：strict0 11/98 + judge v2 87/87 pass = 98/98）。
- 图片一律 base64 内嵌（报告单文件自包含）；judge 的 verdict/category/confidence/reason 原样展示，不改写；三套口径并存（程序原始分 / judge 复核 / 人工终裁待定）。
- 重出报告只读已有产物（`judge/evidence/1_ref.jpg`、`2_pred.jpg`、`candidates/.../blocks.json`、`group_prompt_v3/predictions.json`、`comparison.json`、`input/` 原图），**不重新预测**。

## 7. 当前状态速查（2026-12-18）

- 冻结算法：`scripts/A1-06/split_images_v6.py`（sha256 `f449fbeb0aacb3402d1ebb0110ce973a8c92bcf18e82ee1925a5bd92a03efb62`）。
- V1（9 Task / 177 题）：程序严格 176/177（99.44%）、Task 8/9；人工复核 T3-2 后 177/177、9/9（记录见 `data/A1-06/human_review.json`）。
- electronic_v2（10 Task / 203 题）：严格 175/203（86.21%）、Task 2/10；`missing=1`、`extra=0`、`content_mismatch=24`、`fragment_count_mismatch=7`、`page_sequence_mismatch=7`，Bad 28 行；待 LLM-as-judge + 人工复核（见 `results/A1-08/review_content_mismatch.html`）。
- 未完成：electronic_v2 复核分类、通用修复与回归、服务化、Test-B/C。
