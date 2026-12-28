# jsxst · OCR + 规则试卷切题项目

> 面向题目入库的切题模块：输入试卷图片列表（一个 Task = 一份试卷），输出每道题的碎片坐标 `{page, column, bbox}`。
> 当前阶段：**电子试卷切题原型**（本地 RapidOCR + 规则，无 LLM 调用）；已新增 `service/` 工作台（异步 FastAPI + 队列 + Worker + SQLite/本地存储，支持腾讯云异步切题、阿里云百炼 CutQuestions、切题工作流/工作流2 等策略，预留生产适配器接口）；尚未做真实拍摄场景。

- 最后更新：2026-12-22
- 项目根：`project/jsxst/`（自包含：`.venv/`、`data/a1_ocr/` 均在本目录内）
- 当前冻结算法：**v6**（`scripts/A1-06/split_images_v6.py`，sha256 `f449fbeb…efb62`）
- 当前独立测试集：**electronic_v2**（10 Task / 31 页 / 203 题 / 221 片）

## 现在到哪一步了

| 数据 | 规模 | 口径 | 结果 |
|---|---|---|---:|
| V1 验证集（electronic_v1） | 9 Task / 27 页 / 177 题 / 182 片 | 程序严格 | 176/177（99.44%），Task 8/9（88.89%） |
| V1 验证集（同上） | 同上 | + 人工复核（T3-2 边界微差判正确） | 177/177（100%），Task 9/9（100%） |
| electronic_v2 独立测试集 | 10 Task / 31 页 / 203 题 / 221 片 | 程序严格 | **175/203（86.21%），Task 2/10（20.00%）** |
| electronic_v2 独立测试集 | 同上 | LLM-as-judge + 人工复核 | 尚未进行（28 行 Bad 待复核） |
| A1-09 纯 VLM 基线（deepseek-flash） | 3 Task / 4 页 / 35 题 / 37 片（验证集 3 Task 档） | 程序严格 | **0/35（0.00%）、Task 0/3**；题数 35/35、片数 36/37；AI 辅助初筛 2/35 待人工终裁 |
| A1-10 纯 VLM 针对性优化（3 Task 验证档） | 同上 | 程序严格 | 最佳 v3_zoom **6/35（17.14%）**，IoU 0.697；v1 3/35；像素提示/思考 0/35；语义题数 35/35、片数 37/37 全对 |
| A1-11 OCR/图像候选块 + VLM 分组混合（3 Task 验证档） | 3 Task / 4 页 / 35 题 / 37 片 | 程序严格 | **32/35（91.43%）**，Task 2/3（T1 8/8、T2 11/11、T3 13/16）；VLM 只做分组不预测坐标；0 漏 0 多，37/37 片 |
| A1-12 A1-11 剩余 Bad Case：提示词 + 确定性重叠处理（3 Task 验证档） | 同上 | 程序严格 | prompt_v3 33/35（仅修孤立杂块）；+重叠墨迹归属后处理 **35/35（100%）、Task 3/3**（验证档调后，非独立测试） |
| A1-13 外部模型探索：Qwen3.5-OCR / qwen-vl-ocr（3 Task 验证档） | 同上 | 程序严格 | OCR 文本 Qwen 明显优于本地（LaTeX 结构）；分组 qwen3.5 27/35、qwen-vl 4/35（deepseek 33/35）；纯切题 qwen3.5 16/35（deepseek 最佳 6/35）；Qwen 候选+deepseek 分组 30/35（本地候选 33/35，后处理 35/35） |
| A1-14 混合方案 5 Task dev 验证 | 5 Task / 15 页 / 95 题 / 97 片 | 程序严格 | prompt_v3 **91/95（95.79%）**；+连通域后处理 **93/95（97.89%）、Task 4/5**（T1/T2/T3/T5 全对）；剩余 T4 Q5/Q6 为残差图块跨题合并（候选层待修） |
| A1-15 qwen3.5-ocr 候选 + deepseek 分组 + 后处理（5 Task dev） | 5 Task / 15 页 / 95 题 / 97 片 | 程序严格 | prompt_v3 **94/95（98.95%）**；+后处理 **95/95（100%）、Task 5/5**；T4 Q5/Q6 因完整识别公式解决；OCR 15 页 128s ≈¥0.083 |
| A1-16 qwen3.5-ocr 行 + v6 规则切题（不引入分组 VLM，5 Task dev） | 5 Task / 15 页 / 95 题 / 97 片 | 程序严格 | **93/95（97.89%）、Task 4/5**；仅 T2 Q10/Q11 同界线上移（紧行框 9px 空白带超出 boundary 搜索窗）；规则推理 1.93s、VLM $0 |
| A1-17 qwen3.5-ocr 候选 + deepseek 分组 + 后处理（9 Task V1 验证集） | 9 Task / 27 页 / 177 题 / 182 片 | 程序严格 | prompt_v3 **172/177（97.18%）**；+后处理 **174/177（98.31%）、Task 7/9**；剩余 T7 Q13/Q14 多区域未拆 fragment（同一根因）、T8 Q2 已知 39px 阈值边界；合计 API 成本约 ¥0.25 |
| A1-18 墨迹归属 + 多区域 XY-cut 拆分后处理（9 Task V1，复用 A1-17 候选/分组） | 9 Task / 27 页 / 177 题 / 182 片 | 程序严格 | **176/177（99.44%）、Task 8/9**（T7 Q13/Q14 已修复，预测 177 题/182 片结构全对）；仅剩 T8 Q2 已知 39px 阈值（人工口径 177/177、Task 9/9）；后处理 15.6s、零 API |
| A1-19 候选层墨迹吸附（A 策略）+ 原分组/后处理重跑（9 Task V1） | 9 Task / 27 页 / 177 题 / 182 片 | 程序严格 | **176/177（99.44%）、Task 8/9**；T8 Q8（miss 9→0）、T8 Q14（miss 3→0）修复；仅剩 T8 Q2 39px 阈值（人工口径 177/177、Task 9/9）；T2 Q16 页边残痕 extra 26 仍在；234 块吸附（≤17px），增量 ≈¥0.10 |
| A1-20 规则 0 容差 + VLM judge（A1-19 预测，9 Task V1） | 9 Task / 27 页 / 177 题 / 182 片 | 规则 0 + judge | 规则 0 自动通过 **166/177**；11 flag → judge 10 pass / 1 fail（T1 Q19 下标 0 底部 2 行 6px 截断，待人工终裁）→ **176/177（99.44%）**；judge 11 次 40.2s ≈$0.0026；T8 Q2（39px extra）judge pass |
| A1-21 子行墨迹吸附修订 + judge 重跑（9 Task V1） | 9 Task / 27 页 / 177 题 / 182 片 | 规则 0 + judge | 吸附块 239；T1 Q19 miss 6→0；规则 0 自动通过 **167/177**、flag 10 → judge **10 pass / 0 fail** → **177/177（100%）、Task 9/9**（人工复核待确认）；增量 ≈$0.0088 |
| A1-22 泛化性测试：electronic_v2 独立测试集（冻结 A1-21 流程） | 10 Task / 31 页 / 203 题 / 221 片 | 程序 ≤30px / 规则 0 + judge | **194/203（95.57%）→ 规则0+judge 195/203（96.06%）、Task 6/10**；对照 A1-08 v6 175/203、2/10；剩 8 题=多区域图文拆分（T2 Q17/Q19、T3 Q1/Q2、T10 Q5/Q6）+ 列边界（T8 Q19/Q20）；成本 ≈¥0.32；electronic_v2 自此不再作盲测集 |
| A1-65 外部开源基线 ExamSplit AI（仅 7 个历史 bad case） | 6 Task / 16 页 / 7 个目标 bad case | 人工目检（目标题裁图合格） | 云端主链路 **0/7**、Local 链路（qwen3.5-ocr + deepseek-flash）**1/7**（仅 Task16-4 基本完整）；两套链路目标题号均 7/7 检出；假双栏/半栏裁切、宽横条串栏；结论：不直接用开源项目 |
| A1-66 腾讯云异步试卷切题（对比方法，仅 7 个历史 bad case） | 6 Task / 16 页 / 7 个目标 bad case | 人工目检（目标题裁图合格） | 目标题号 **7/7** 检出；原始单条裁图 **6/7 合格**（合并相邻空文本图块 7/7；仅 Task95-5 Q5 被拆为题干+A/B 与空文本 C/D 图块）；跨页 5 题（T11 Q5/Q11/Q17、val_test T2 Q9/Q17）返回多坐标 `CoordPageIndex`；价格 **0.24 元/页**、1,000 页预付 200 元、首次开通共享 1,000 次免费包/1 年；16 页用免费额度、现金 0 元 |

- 验收目标（用户 2026-12-18 冻结）：题目正确率 ≥99%、Task 完全正确率 ≥90%、额外错误题目 0。
- 结论：**前三级逐步扩展都在「修补后通过」，真正未参与调参的 electronic_v2 只有 86.21%/20%，当前未达验收，需先复核再优化。**
- A1-09 纯 VLM 基线（仅 3 Task 验证档）已跑完：题号/题数全对但坐标框不达标，严格 0/35；详见 [A1-09 报告](results/A1-09/report.md)。
- A1-10 验证集针对性优化已跑完：归一化+反套框 3/35、逐片局部放大细化 6/35（最佳）、像素提示/思考模式 0/35；纯 VLM 仍无法达到坐标验收，建议转“VLM 语义 + 图像/OCR 细边界”混合方案（详见 [A1-10 报告](results/A1-10/report.md)）。
- A1-11 混合架构已直接测试：OCR/图像候选块（B1..Bn）+ VLM 只输出 `block_ids` 分组与 ignored（不输出坐标）→ 程序按块 bbox 生成 fragment；3 Task 严格 **32/35（91.43%）**、T1/T2 全对、0 漏 0 多；剩余 3 题（T3）为标题墨迹重叠/杂块误归，待后处理修复（详见 [A1-11 报告](results/A1-11/report.md)）。
- A1-21 修了 A1-20 judge 唯一 fail：T1 Q19 下标“0”连通域只有 47.6%（20/42px）落在 OCR 行框内，被 ≥50% 吸附门槛拒掉；放宽为“覆盖率 0.2–0.5 且与块水平重叠≥50%、垂直接触也扩框”后 B92 底 1250→1256，miss 6→0。9 Task 重跑：规则 0 自动通过 167/177、flag 10，judge **10 pass / 0 fail** → **177/177（100%）、Task 9/9**（人工复核页 `results/A1-21/judge_review.html`）。吸附块 234→239，其余仅 T4 Q1 bbox +2px 空白边；增量 ≈$0.0088（详见 [A1-21 报告](results/A1-21/report.md)）。
- A1-22 泛化性测试（冻结 A1-21，electronic_v2 10 Task/31 页/203 题/221 片）：程序 ≤30px 194/203（95.57%）、Task 5/10；规则 0 + judge（结构硬失败判错）**195/203（96.06%）、Task 6/10**，较 A1-08 v6（175/203、2/10）高约 10pp，但未达 ≥99%/≥90%。剩余 8 题：多区域并排图文拆分失败/过拆 6 题 + 列边界错 2 题（横版三栏界 x1511 vs Q19 内容到 1569）；OCR≈¥0.19、分组≈¥0.11、judge≈¥0.02。electronic_v2 自此已参与评估，不再作盲测集（详见 [A1-22 报告](results/A1-22/report.md)）。
- A1-65 外部开源基线 ExamSplit AI（仅 7 个历史 bad case / 6 Task / 16 页）：云端主链路人工目检 0/7 合格；Local 小模型链路（原规则 + qwen3.5-ocr + deepseek-flash）仅 Task16-4 基本完整、1/7 合格；两套链路目标题号均 7/7 检出，但主要败在版面分栏与几何边界（16 页中 12 页被原规则误判双栏，半栏裁切/宽横条串栏；VLM 拒绝不应用修正）。**结论：不直接把开源方案作为主干**；仅限定于这批困难样例，未跑全量 99 Task（详见 [A1-65 报告](results/A1-65/report.md)）。
- A1-66 腾讯云异步试卷切题对比方法（首轮 7 个历史 bad case / 6 Task / 16 页；补充 val_reg Task 1–10 / 10 Task / 31 页）：首轮目标题号 **7/7** 检出；人工目检原始单条裁图 **6/7 合格**（合并相邻空文本图块后 7/7），仅 Task95-5 Q5 被拆为“题干+A/B 图”与空文本“C/D 图”两条；跨页 5 题（T11 Q5/Q11/Q17、val_test T2 Q9/Q17）确实以多坐标 `CoordPageIndex` 合并返回；API 共 126 条/125 有效题 vs 参考 125。补充 Task 1–10：题数 **10/10 与参考一致**（196 条 = 196 题），跨页 3 题（T2 Q6、T10 Q7/Q11）、同页多区域 2 题（T5 Q7、T8 Q10），2 个空文本整题（T1 Q18、T4 Q22，框完整不能当孤儿图块丢弃）；累计 47 页免费额度、现金 0 元（刊例价等值 11.28 元）。价格：**0.24 元/页**后付费，1,000 页预付费 200 元，首次开通共享 1,000 次免费包/1 年。结论：这批样例上明显优于 ExamSplit 两套链路（详见 [A1-66 报告](results/A1-66/report.md)）。
- A1-20 跑了“0 容差规则前置 → 11 个 flag 交 deepseek-flash VLM judge（4 图证据：参考裁图/预测裁图/标注总览/差异放大；标准：截断/混入他题/缺元素=fail，空白/边距/抗锯齿/参考带入=pass）”：规则自动通过 166/177，judge 10 pass / 1 fail（**T1 Q19 分母 x₀ 下标 0 底部 2 行、6px 被切**，此为程序 ≤30px 口径漏掉的真实截断），规则+judge **176/177（99.44%）**；原程序唯一 fail T8 Q2（39px extra）被 judge 判 pass。judge 文字理由有方向说反（≥5/11），verdict 需按 `results/A1-20/judge_review.html` 人工复核（11 题 × 4 图）；成本 11 calls 40.2s ≈$0.0026（¥0.019）。
- A1-19 按 A 策略实现候选层“墨迹吸附”（text 块框扩展到所属连通域，全块竞争归属、≥50% 覆盖、每边≤0.75×字号）：234 块扩框（最大 17px），T8 Q8 miss 9→0、T8 Q14 miss 3→0；重跑 9 Task 分组+后处理仍 **176/177（99.44%）、Task 8/9**（仅 T8 Q2 39px 阈值；人工口径 177/177、9/9），增量 ≈¥0.10。若把 miss/extra 容差改 0：自动通过 166/177、flag 11 题（4 真实边界/噪点 + 7 良性抗锯齿/参考裁边）。T2 Q16 页边残痕仍待候选过滤（详见 [A1-19 报告](results/A1-19/report.md)）。
- A1-18 已把连通域墨迹归属扩展到全部他题块并支持多区域拆分：9 Task V1 从 174/177 提升到 **176/177（99.44%）、Task 8/9**，T7 Q13/Q14 通过（Q14 左文字+右电路图 2 片；Q13 L 形 2 片），预测 177 题/182 片结构全对；仅剩 T8 Q2 已知 39px 阈值边界（人工口径则 177/177、Task 9/9）。仍未触碰独立测试集（详见 [A1-18 报告](results/A1-18/report.md)）。
- A1-17 当前 OCR+VLM 方案在 **9 Task V1（27 页 / 177 题 / 182 片）** 验证：prompt_v3 172/177（97.18%），+后处理 **174/177（98.31%）、Task 7/9**（T1–T6、T9 全对；T7 17/19、T8 21/22）。剩余 3 题：T7 Q13/Q14 同一根因——同栏内左右并列/ L 形多区域未拆 fragment（Q14 文字+电路图 extra 10543px，IoU 0.492；Q13 extra 608px）；T8 Q2 为已知 BC-15 同型 39px 阈值边界（内容完整）。成本：Qwen OCR 27 页 250.9s ≈¥0.16，deepseek 分组 9 次 40.2s ≈$0.0126，合计约 ¥0.25（详见 [A1-17 报告](results/A1-17/report.md)）。下一步：fragment 按大空白带做多区域拆分后回归 9 Task。
- A1-16 已测“qwen3.5-ocr 行识别 + v6 规则切题（不引入分组 VLM）”：**93/95（97.89%）、Task 4/5**，仅 T2 Q10/Q11 因 qwen 行框紧、9px 空白带超出 rule boundary 0.3×字号搜索窗导致切分线上移（miss/extra 456px）；规则推理 1.93s、VLM 成本 $0。可做通用 boundary 搜索窗自适应后复测（详见 [A1-16 报告](results/A1-16/report.md)）。
- A1-15 用 qwen3.5-ocr 行识别替换本地 OCR 候选源，5 Task dev 验证 **95/95（100%）、Task 5/5**：Qwen 完整识别 Q5 C/D 与 Q6 集合公式（LaTeX），T4 Q5/Q6 不再出现残差块 B25 跨题合并；T5 Q1 的标题重叠仍由墨迹归属后处理修掉。代价是 OCR 15 页 128s、约 ¥0.083；本地候选方案为 93/95、Task 4/5（详见 [A1-15 报告](results/A1-15/report.md)）。下一步：9 Task V1 回归 + 独立测试；A1-08 / electronic_v2 仍未触碰。
- A1-14 混合方案 5 Task dev 验证完成：prompt_v3 91/95（95.79%），加连通域墨迹归属后处理 **93/95（97.89%）、Task 4/5**；T5 Q1/Q8 与 3 Task 同型的边界墨迹泄漏被后处理修复（T5 20/20）。剩余 2 题均在 T4：残差图块 B25 跨 Q5/Q6 合并（extra 2294 / miss 197），根因是膨胀把 18px 空白行桥接、候选层未按空白行拆块；建议候选生成沿空白行/题号锚点拆分残差块，修复后复测 5 Task 再扩 9 Task（详见 [A1-14 报告](results/A1-14/report.md)）。
- A1-13 外部模型探索完成（3 Task 验证档）：**Qwen3.5-OCR / qwen-vl-ocr 的文本与公式识别明显强于本地 RapidOCR**（LaTeX、行级定位；4 页成本约 ¥0.03 / ¥0.01）；但特化 OCR VLM 在语义分组/纯切题上弱于 deepseek-flash 或不可用（分组 27/35、4/35 vs 33/35；纯切题 16/35、0/35 vs deepseek 最佳 6/35）；用 qwen3.5-ocr 行框替换本地候选后 deepseek 分组 30/35，不如本地候选 33/35（+后处理 35/35）。建议 Qwen3.5-OCR 用于文字/公式转写而非切题坐标；主链路保持本地候选+deepseek 分组+墨迹后处理（详见 [A1-13 报告](results/A1-13/report.md)）。
- A1-12 已分解剩余 3 题：Q1/Q8 是候选框与已 ignored 标题的像素级重叠（VLM 分组正确，**提示词无法修**）；Q14 是孤立杂块误归（prompt_v3 收窄过滤规则可修；过宽的 prompt_v2 会误伤合法小候选块 29/35）。prompt_v3 + 连通域墨迹归属后处理在 3 Task 验证档达到 35/35、Task 3/3（详见 [A1-12 报告](results/A1-12/report.md)）；下一步扩 9 Task 回归，并探索 Qwen3.5-OCR / qwen-vl-ocr（A1-13，待 API Key）。
- 详细过程见 [研发过程回顾](results/RND_PROCESS.md)。

## 文档地图（总入口，按需展开）

**不要一次读完全部文档**。先读本页掌握全局，再按任务进入对应模块：

| 想看什么 | 文档 | 内容 |
|---|---|---|
| 研发历程、四级扩展、每次暴露的问题与教训 | [results/RND_PROCESS.md](results/RND_PROCESS.md) | 3 Task → 5 → 9 → 10 Task 全过程 |
| 历史上出现过的 Bad Case 类型（16 类）与案例 | [results/bad_cases/README.md](results/bad_cases/README.md) | 已解决/未解决均保留，每类最多 3 例 |
| 每轮实验（A1-02～A1-08）的报告与页面 | [results/README.md](results/README.md) | 实验索引、结果表、产物路径 |
| 数据集来源、筛选、划分、目录约定 | [datasets/README.md](datasets/README.md) | V1 / electronic_v2、去重证据、后续 Test-B/C |
| 脚本/冻结算法怎么跑 | [scripts/README.md](scripts/README.md) | 各版本入口与运行命令 |
| 数据目录结构与文件含义 | [data/README.md](data/README.md) | predictions / comparison / bad_cases / crops … |
| 后端服务与接口 | [service/README.md](service/README.md) | 异步 FastAPI + 队列 + Worker 工作台（上传/排序/策略解析/成本统计/框选查看） |
| 给 Agent 的硬约束与工作流 | [AGENTS.md](AGENTS.md) | 必须先读的规则、路由、检查清单，**面向 AI 代理** |

> 上级工作区还有一份 `AGENTS.md`，管的是简历与求职约束，和本项目文档并行，不要混用。

## 目录结构

```
project/jsxst/
├── README.md            # 总文档（人看）
├── AGENTS.md            # Agent 入口与硬约束
├── docs/                # 方案文档（含原 interview/A1-整页作业识别入库复测.md）
├── .venv/               # 本地 Python 环境（已 gitignore）
├── datasets/            # 数据集（原图 + 原始标注 + dataset.json/manifest.json）
│   ├── dev/electronic_v1/   # V1 映射说明（原数据在 data/a1_ocr/local/clean_math_v1）
│   └── test/electronic_v2/  # A1-07 新测试集（31 页原图 + manifest + dataset）
├── scripts/             # 各轮脚本与冻结算法
│   ├── A1-02 … A1-08/
│   └── bad_case_library/
├── data/                # 实验落盘数据（predictions/reference/comparison/crops/ocr_cache）
│   ├── a1_ocr/              # 早期 OCR 实验归档与原始数据集（原 interview/a1_ocr）
│   ├── A1-02 … A1-08/
│   └── bad_cases/library.json
├── results/             # 报告、可视化页面、哈希清单
│   ├── README.md            # 实验索引
│   ├── RND_PROCESS.md       # 研发过程
│   ├── bad_cases/README.md  # Bad Case 类型库
│   ├── A1-02 … A1-08/       # report.md / index.html / review_*.html
└── service/             # 异步 FastAPI + 队列 + Worker 工作台（app/、requirements.txt、README.md）
```

## 算法一句话

每页先二值化找竖向空白带分栏 → 每栏独立 RapidOCR → 左缘编号槽找题号/大题标题锚点（缺口 2–4 用局部 2× OCR 补）→ 题号上方找空白带定边界，连通域保护 + 重叠边界横向分簇 → 按行区间取墨迹包围盒（过滤页边竖线/像素页脚）→ 跨栏/跨页按题号连续性拼为多 fragment。

## 关键约定（详见 AGENTS.md）

1. **历史归档不改**：`data/a1_ocr/` 与各轮已冻结的 `data/`、`results/` 不覆盖；新实验开新编号目录（A1-09…）。
2. **冻结与留痕**：测试前先冻结算法副本并记录 sha256；首次测试结果永久保留；参与过优化的数据只能作为回归集，不能再当独立测试集。
3. **推理不读标注**：切题阶段只读原始图片；参考标注只在评估阶段打开。
4. **三套口径并存**：程序原始分（不可改） / LLM-as-judge 复核 / 人工终裁；报告同时写，不互相替换。
5. **Bad Case 必入库**：每个新问题类型都要补进 `results/bad_cases/README.md` 与 `data/bad_cases/library.json`；已解决类型也保留；每类最多 3 个代表案例。
6. **模型限制**：只用用户授权的 qwen/deepseek 两个模型 ID（详见上级 AGENTS.md），密钥不落盘；当前切题流程不调用 LLM。

## 当前待办（按优先级）

1. electronic_v2 的 28 行 Bad（24 content_mismatch、3 仅结构错、1 漏题）做 LLM-as-judge + 人工复核，按根因回填 BC-16。
2. 针对复核出的根因做通用修复（不针对单卷特判），在 V1 做回归，再在 electronic_v2 复测并按三套口径汇报。
3. 达标后冻结电子卷切题模块，按计划推进 Test-B（external_v1）/ Test-C（camera_v1）与服务化。
