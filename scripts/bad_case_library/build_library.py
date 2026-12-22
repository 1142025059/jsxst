"""Build the consolidated project bad-case library (by type, max 3 examples per type).

Outputs:
  project/jsxst/data/bad_cases/library.json
  project/jsxst/results/bad_cases/README.md

Policy: record every bad-case type ever encountered (even if already fixed);
per type keep at most 3 representative examples.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "data/bad_cases/library.json"
OUT_MD = ROOT / "results/bad_cases/README.md"

TYPES = [
    # ---------------- Stage 1: OCR / VLM 转写实验 ----------------
    dict(
        id="BC-01", stage="阶段一·OCR/VLM 转写", title="OCR 选项阅读顺序不等于字母顺序（CDAB / BCA）",
        category="algorithm", status="solved", first_seen="20261216 选项重排实验（3 页 / 7 题）",
        solved_in="排序规则（仅当字母重排后恰为 ABC/ABCD 时按字母重排）",
        description="RapidOCR 返回检测框的阅读顺序；页面轻微倾斜时同一行选项框顶边 y 不同，行内顺序错乱，导致 A–D 顺序错误。",
        fix="取选项首字母，仅当排序后恰为 ABC 或 ABCD 时按字母重排；无法修复文字本身错误。",
        occurrences="3 页开发页 7 道选择题：原始选项顺序正确 3/7（42.86%），重排后 5/7（71.43%）",
        examples=[
            dict(case="0005·第4题", experiment="A1-OCR 选项实验", observation="OCR 顺序 CDAB（C.9, D.无数, A.7, B.8）", outcome="重排后 ABCD，与标注一致"),
            dict(case="0005·第5题", experiment="A1-OCR 选项实验", observation="OCR 顺序 BCA", outcome="重排后 ABC，与标注一致"),
            dict(case="0005·第3题", experiment="A1-OCR 选项实验", observation="字母顺序 ABC 正确，但文本为手写体，「等边三角形」→「等边三扇形」、「正方形」→「正秒」", outcome="重排无法修复，仍判错"),
        ],
    ),
    dict(
        id="BC-02", stage="阶段一·OCR/VLM 转写", title="OCR 字符/公式误识（手写体、上下标、符号）",
        category="algorithm", status="open", first_seen="A1-OCR 选项实验 / 四组整页实验",
        solved_in="未完全解决；局部视觉复核对部分题有效（OCR+局部复核 9/28→19–21/28）",
        description="OCR 对涂改、手写、分式上下标、方框等识别失真；高置信度也可能识别错，OCR 完全漏检的框无置信度可筛。",
        fix="局部放大/局部视觉复核可救回部分（正方形恢复），但置信度 0.96 的「等边三扇形」仍错；根因需换更强模型或视觉复核。",
        occurrences="整页四组实验：OCR+LLM 两组均 9/28；OCR+局部视觉复核 19/28（千问）、21/28（DeepSeek）",
        examples=[
            dict(case="0005·三3", experiment="A1-OCR 选项实验", observation="等边三角形→等边三扇形（conf≈0.96）、正方形→正秒", outcome="高置信度错误，规则无法修"),
            dict(case="0004·一1", experiment="A1-OCR 选项实验", observation="C. 一样长 被读成 C! 一样长（conf 0.874）", outcome="选项 C 文本错误，判错"),
            dict(case="0005·口算/判断", experiment="A1-OCR 整页实验", observation="四舍五入→四舍五人、99□876→99876 等", outcome="OCR+LLM 下游错误传播"),
        ],
    ),
    dict(
        id="BC-03", stage="阶段一·OCR/VLM 转写", title="整行题号 OCR 漏检（如「11. 已知双曲线…」没有出框）",
        category="algorithm", status="solved", first_seen="pilot4_v2 Task3",
        solved_in="v3 分栏 + 局部 2× OCR 补漏号（原 11 行被分式打散为 x2/y²/=1(...) 等碎片）",
        description="含分式/上下标的混排长行在整页/整栏尺度下检测漏框，题号块不存在；分栏后仍漏时，相邻题号缺口触发局部放大 2× 重跑 OCR 找回。",
        fix="先分栏分别 OCR；同栏题号缺口 2–4 时裁编号槽小图，反色+2× 放大 OCR；只验收落在缺口区间的数字。",
        occurrences="pilot4_v2 T3 第 11 题缺失（10/12 相邻）；A1-03 T4 Q14、A1-05 T1 Q9/T2 Q12/T3 Q7/Q17 由局部探测找回",
        examples=[
            dict(case="pilot4_v2·T3 Q11", experiment="pilot4_v2", observation="整页 OCR 无 11. 行，10 与 12 被并成一题", outcome="v3 局部 2× OCR 识别 11（0.999）补回锚点"),
            dict(case="A1-02·T5 Q20", experiment="A1-02", observation="新栏唯一题，首行公式混排无 20. 锚点", outcome="v4 按期望题号 20 引导，局部 OCR 读出 20.B（0.84）找回"),
            dict(case="A1-04·T3 Q17", experiment="A1-04", observation="同栏已有 16，17 漏检、18 在下一栏，缺口不满足同栏触发", outcome="v5 跨栏尾部探测找回"),
        ],
    ),
    dict(
        id="BC-04", stage="阶段一·OCR/VLM 转写", title="VLM 擅自补全作答模板/占位符（凭空多写（）与比较式）",
        category="prompt/model", status="mitigated", first_seen="20261216 整页四组实验（qwen/deepseek 直接视觉）",
        solved_in="提示词固定空字段与占位规范后部分缓解，但仍不稳定；需后端“原文外字符”校验",
        description="模型按常见试卷模板补出原文没有的作答空位：等号后加（）、排序题后加（）＞（）＞（）＞（）。内容本身不错但按忠实原文判错。",
        fix="提示词约束“只录原文、无括不回填”；后端比对/规则校验原文中不存在的模板行，必要时局部视觉复核。",
        occurrences="DeepSeek 直接视觉唯一失败 0005 四1（8 处括号）；Qwen 直接视觉唯一失败 0002 一2（尾部比较式）；OCR+局部复核改善",
        examples=[
            dict(case="0005·四1（DeepSeek 直接视觉）", experiment="整页四组实验", observation="原文 0.57+0.43= 后为空（手写答案），模型补成 0.57+0.43=（）（共 8 处）", outcome="严格评分唯一失败；提示词后反复波动"),
            dict(case="0002·一2（Qwen 直接视觉）", experiment="整页四组实验", observation="原文只有数字排列，输出末尾多出一行（）＞（）＞（）＞（）", outcome="唯一单题失败（补空 options 后 27/28）"),
            dict(case="0005·口算（OCR 方案）", experiment="整页四组实验", observation="OCR 将手写答案 28 与题干混合（烙7张饼…要用（28）分钟）", outcome="下游 LLM 难以区分题干与答案"),
        ],
    ),
    dict(
        id="BC-05", stage="阶段一·OCR/VLM 转写", title="VLM 结构化输出缺少必填字段（非选择题未返回 options）",
        category="schema", status="solved", first_seen="20261216 整页四组实验（Qwen 直接视觉 0005）",
        solved_in="后端字段校验 + 缺省补 []（field_check.py）；schema 告警与内容评分分离",
        description="Prompt 要求每题四字段、非选择题 options 为空数组，但 Qwen 给 6 道非选择题漏写 options 键，parse() 断言抛 KeyError，整页 11 题被拒收。",
        fix="后端解析时对缺失 options 补 [] 并记 schema warning；选择题 options 仍必须存在且有序；结构错误不与内容错误混算。",
        occurrences="Qwen 0005 共 6 题缺 options：判断 2–5 题 + 第四大题 1–2 题；严格口径 16/28 → 补齐后 27/28",
        examples=[
            dict(case="qwen-vision-0005", experiment="整页四组实验", observation="6 道非选择题（判断 2–5、四1–2）JSON 无 options 键；另有 Markdown 代码围栏包 JSON（解析器已兼容不扣分）", outcome="严格口径整页 11 题被拒（16/28）；后端补 [] 后 27/28"),
        ],
    ),
    # ---------------- Stage 2: OCR + 规则切题 A1-02 → A1-06 ----------------
    dict(
        id="BC-06", stage="阶段二·规则切题", title="图表小数刻度 25.0/20.0/15.0 被正则误判为题号",
        category="algorithm", status="solved", first_seen="A1-02 dev（Task4）",
        solved_in="v4：排除小数分隔符 + 题号列 x 簇 + 编号序列校验",
        description="柱状图纵轴刻度文本以「25.」「20.」「15.」开头且左缘在编号槽内，命中 ^(\\d{1,2})[.．、]；插入 3 个假锚点后 Q13 被拦腰截断、Q14 锚点丢失、Q15/Q20 同号错配。",
        fix="正则要求点号后不紧跟数字；要求题号左缘 x 贴近该栏题号列；锚点只能顺延或缺口 2–4；不符合者拒绝。",
        occurrences="A1-02 Task4 共 7 行（Q13、Q14、Q15#1、Q20#1 + 多余 25、15#2、20#2）",
        examples=[
            dict(case="A1-02·T4 Q13", experiment="A1-02", observation="真 Q13 y230–582 被 y350 假锚点 25 截断", outcome="v4 不再把 25.0 当题号，Q13 完整"),
            dict(case="A1-02·T4 Q14", experiment="A1-02", observation="Q14 的 OCR 只返碎片 2c，无锚点 → 缺失", outcome="v4 由 13→15 缺口局部 OCR 补回 14（0.997）"),
            dict(case="A1-02·T4 Q15/Q20", experiment="A1-02", observation="假 15/20 顶替成同号第二次出现 → 页序/数量错配", outcome="v4 序列校验拒绝，归属恢复"),
        ],
    ),
    dict(
        id="BC-07", stage="阶段二·规则切题", title="中文「一、二、三、四、」小题被只当大题标题 → 整页无锚点漏检",
        category="algorithm", status="solved", first_seen="A1-02 dev（Task3 第 3 页 加试卷）",
        solved_in="v4：无阿拉伯小题时把连续中文序号升级为小题锚点（映射 加试1–加试4）",
        description="加试卷题号为中文一、二、三、四，原 anchors 只把「中文+顿号」当大题标题（题号 None），该页没有任何数字题号，markers 为空直接 continue。",
        fix="若该栏/页出现连续中文序号、后跟正文且无阿拉伯题号，则把它们当作小题题号并按顺序输出。",
        occurrences="A1-02 Task3 共 4 题（加试1–4 全漏）",
        examples=[
            dict(case="A1-02·T3 加试1", experiment="A1-02", observation="一、… 40 分，无数字题号，整页 0 锚点", outcome="v4 识别为加试1–4，题数恢复"),
            dict(case="A1-02·T3 加试2–4", experiment="A1-02", observation="同上，整页 4 题全漏", outcome="v4 全部恢复 15/15"),
        ],
    ),
    dict(
        id="BC-08", stage="阶段二·规则切题", title="页脚行 OCR 漏检 → 最后一题吞入整行版权/页脚",
        category="algorithm", status="solved", first_seen="A1-02 dev（Task2 第 4 页 Q19）",
        solved_in="v5：像素底部墨迹簇页脚边界（不再依赖 OCR 文本）",
        description="第 4 页底部版权/页脚行未出现在 OCR 结果，footer 回退页高 2400，Q19 的墨迹包围盒延伸到 y2181，把页脚裁进题目。",
        fix="基于 mask 找底部孤立短墨迹簇（单行高、上方大空白、窄/居中），取其上沿作 footer，而非等 OCR。",
        occurrences="A1-02 Task2 Q19（1 行）",
        examples=[
            dict(case="A1-02·T2 Q19", experiment="A1-02", observation="页脚「Z20 名校联盟…第4页 共4页」OCR 无输出；Q19 框伸到 y2181", outcome="v5 像素页脚把页脚行截掉，通过"),
        ],
    ),
    dict(
        id="BC-09", stage="阶段二·规则切题", title="页码数字 y 未达 0.94h 阈值 → 最后一题吞入页码",
        category="algorithm", status="solved", first_seen="A1-02 dev（Task3 Q8、Q11）",
        solved_in="v5：同样由像素页脚簇 + 取消 0.94h 硬阈值",
        description="页面底部只有纯页码「1」「2」，y≈2069（约 0.862h），代码要求纯数字页码 y>0.94h 才算页脚，footer 保持 2400，末题框吃到 y2095。",
        fix="识别“末尾独立短行 + 上方空白 ≥1.5×字号”的墨迹簇为页脚，不设 0.94h 硬阈值；OCR 数字作为辅助证据。",
        occurrences="A1-02 Task3 Q8、Q11（2 行）；A1-05 起 dev 回归通过",
        examples=[
            dict(case="A1-02·T3 Q8", experiment="A1-02", observation="页码「1」y≈2069；Q8 框吞到 y2095", outcome="v5 像素页脚截断，通过"),
            dict(case="A1-02·T3 Q11", experiment="A1-02", observation="页码「2」同上", outcome="v5 通过"),
        ],
    ),
    dict(
        id="BC-10", stage="阶段二·规则切题", title="页边竖线/装饰线被计入墨迹包围盒，裁入题目",
        category="algorithm", status="solved", first_seen="A1-04 test set（Task2）",
        solved_in="v5：页面左右 3% 边缘长竖线过滤（含 ±6px 邻带）",
        description="页面装订线/边框竖线贯穿多行，区间内 mask 非零像素最大/最小 x 把它带进 bbox，多出数百到数千墨迹，内容其实完整。",
        fix="检测页面左右边缘内纵向延伸 ≥30% 页高、密度 ≥12% 的竖线列，清除该列及邻带。",
        occurrences="A1-04 共 6 行（T2-8/9/10/11 左侧竖线 482–1278px；T2-15/16 右侧 1048/3677px）；A1-05 全部修复",
        examples=[
            dict(case="A1-04·T2 Q8", experiment="A1-04", observation="框 x0=9，带入 x≈13–18 左边线 482px", outcome="v5 过滤边缘竖线后通过"),
            dict(case="A1-04·T2 Q15", experiment="A1-04", observation="多出 3677px 全在 x≈1691–1695 右边线", outcome="v5 通过"),
            dict(case="A1-04·T2 Q11", experiment="A1-04", observation="左侧边线多 1278px", outcome="v5 通过"),
        ],
    ),
    dict(
        id="BC-11", stage="阶段二·规则切题", title="题间边界切入题内：切掉上标/分式/分段函数，或吞下一题顶部",
        category="algorithm", status="solved", first_seen="A1-04 test set（T4-1、T2-12、T2-13）",
        solved_in="v5 连通域边界保护（部分）；v6 重叠边界横向分簇（T2-13）",
        description="靠锚点上方空白带/最少墨迹行定切点：空白带受邻近标题/图形影响时中点偏上，切入本题上标（指数 10）或分段函数顶行；下边界又可能吞进下题顶部。",
        fix="连通域保护：切点不得穿过题号行组件，保护紧贴上方的上标/分式碎片，上方有干净空白才移动；对左右并排重叠使用 v6 重叠分区。",
        occurrences="A1-04：T4-1（指数 10 缺失 130px）、T2-12（上切 30px/下吞 264px）、T2-13（分段函数顶行 226px）",
        examples=[
            dict(case="A1-04·T4 Q1", experiment="A1-04", observation="上边界晚 17px，切掉 (1-i)/(1+i) 指数 10（130px）", outcome="v5 连通域守卫生效，dev 回归 95/95 通过"),
            dict(case="A1-04·T2 Q12", experiment="A1-04", observation="上边界切分式顶部 30px；下边界吞 13 题顶部 264px", outcome="v5 边界保护后通过"),
            dict(case="A1-04·T2 Q13", experiment="A1-04", observation="上边界切掉分段函数第一行上半 226px", outcome="v5 恢复顶行；底部仍与 Q14 重叠 → v6 修复"),
        ],
    ),
    dict(
        id="BC-12", stage="阶段二·规则切题", title="同栏左右并排且纵向重叠（分段函数尾行 vs 下一题电路图），单一水平切分无法归属",
        category="algorithm", status="solved", first_seen="A1-04/A1-05 test set（Task2 Q13/Q14）",
        solved_in="v6：_resolve_overlaps 横向空白聚簇 + 允许题间矩形重叠 + 一题多 fragment",
        description="Q13 分段函数第二行（y1904–1921 左半）与 Q14 电路图（y1905 起右半）在同一纵带；全栏一条横线必然切掉其一。",
        fix="边界带内提取连通域按 x 空白聚簇；上一题溢出簇作为尾片追加，当前题擦除溢出簇后按 x 空白拆多片；两题矩形允许重叠。",
        occurrences="A1-05 test T2-13/T2-14（2 行）；A1-06 修复后 81/82，仅余 T3-2 阈值微差",
        examples=[
            dict(case="A1-05·T2 Q13", experiment="A1-05", observation="Q13 尾行 y1904–1921 被边界切掉", outcome="v6 追加尾片 [420,1904,688,1918]"),
            dict(case="A1-05·T2 Q14", experiment="A1-05", observation="Q14 文字+电路图被边界合/切错", outcome="v6 输出文字框+电路图框两片，Q13/Q14 均通过"),
        ],
    ),
    dict(
        id="BC-13", stage="阶段二·规则切题", title="连续多片/跨页/跨栏题归属与续片",
        category="algorithm", status="solved", first_seen="pilot4 v2-v3 / A1-02～A1-06",
        solved_in="v3 跨栏/跨页续接（下栏首题号=上一题+1 则顶部余段续接）；v5 无题号栏作为多区域续片、大题标题保护",
        description="题目跨页或跨栏时需输出多个 fragment；初版把续栏内容误当新题、或把栏首大题标题拼进上一题。",
        fix="按全局题号连续性判断续片；续接前检查上方是否有大题标题（有则作边界屏障）；支持一题多 fragment 输出。",
        occurrences="dev：T2 Q6、T5 Q7 均 2 片；test：T2 Q6 跨页 2 片、T3 Q10 跨栏 2 片；v4 初版曾把页首标题误续接，已修",
        examples=[
            dict(case="pilot4_v2·T2 Q6", experiment="pilot4", observation="第 1 页底题干+图，第 2 页顶选项，原被拆成两题", outcome="跨页续接后 1 题 2 片"),
            dict(case="pilot4_v2·T3 Q7", experiment="pilot4", observation="第 1 栏底题干、第 2 栏顶选项", outcome="跨栏续接后 1 题 2 片"),
            dict(case="A1-03 v4 初版", experiment="A1-03", observation="页首大题标题被当作续片拼进上一题", outcome="增加 heading_above 保护后修复"),
        ],
    ),
    dict(
        id="BC-14", stage="阶段二·规则切题", title="原始标注拆片/粒度差异导致误判（文字+电路图被拆成 2 片）",
        category="annotation", status="annotation_issue", first_seen="A1-04 test set（T2-14）",
        solved_in="未改算法；评估口径记录为题级并集/人工复核处理",
        description="参考标注按版面元素拆片：T2-14 被拆成文字框 + 电路图框两片；算法按整题输出单片且内容完整，片数 1≠2 被判错。T2-13 参考也拆了主框+17px 细条。",
        fix="不拟合标注；评估上区分标注问题：以题级并集覆盖判断，或人工复核记录，不修改参考原始标注。",
        occurrences="A1-04 test T2-14（1 行，另有 T2-13 被拆 2 片放大差异）；A1-06 中题级通过",
        examples=[
            dict(case="A1-04·T2 Q14", experiment="A1-04", observation="参考：文字框 [153,1929,1088,2139] + 图框 [1129,1905,1514,2213]；预测单片 [159,1904,1505,2202 附近] 完整", outcome="归类 annotation_error，不视为算法实质错"),
        ],
    ),
    dict(
        id="BC-15", stage="阶段二·规则切题", title="评估阈值对框边微差敏感（39px > 30px 被判 content_mismatch）",
        category="evaluation", status="evaluation_policy", first_seen="A1-04 / A1-06 test set（T3-2）",
        solved_in="不调阈值；正式程序分保留 + 人工复核终裁",
        description="T3-2 预测框底边比参考多 6px，多出 39 个墨迹像素（y557–559，分式/根号底缘），IoU 0.9385、内容一致；阈值 30px 使其判错。",
        fix="评估分为程序自动分（原样保留）与人工复核终裁；边界微差归为非实质；不得为了让单题通过而调阈值。",
        occurrences="T3-2（A1-04 v4、A1-05 v5、A1-06 v6 均在 test 判错）；V1 人工终裁判为正确（177/177）",
        examples=[
            dict(case="A1-06·T3-2", experiment="A1-06", observation="ref [105,407,820,557] vs pred [106,410,818,563]；miss 0, extra 39px, IoU 0.9385", outcome="用户人工复核判为正确；程序原始 81/82 保留"),
        ],
    ),
    dict(
        id="BC-16", stage="阶段二·规则切题", title="独立测试集（electronic_v2）泛化退化：错位/边界错/结构/漏题待复核",
        category="open", status="open", first_seen="A1-08（electronic_v2，未见过的 Train 数学卷）",
        solved_in="未解决（待根因复核；本轮不做样本分析）",
        description="冻结 v6 在 electronic_v2 上从 V1 的 99.44%/88.89% 掉到 86.21%/20.00%；严格 28 行 Bad：24 道 content_mismatch、3 道仅结构错、1 道漏题（extra=0）。部分题坐标整体偏移数百至上千像素，疑似规则过拟合特定版面。",
        fix="待逐题 LLM/人工复核并按根因归类；候选方向：固定编号槽 2× 扫描、更强版面/视觉兜底、不针对单题加规则。",
        occurrences="A1-08 electronic_v2：28 行（24 content_mismatch + 3 仅结构 + 1 missing；Tt08-9 漏题；涉及 t01/t02/t03/t04/t05/t06/t08/t10）",
        examples=[
            dict(case="Tt01-1-0", experiment="A1-08", observation="ref p1 [145,770,1179,955] vs pred [152,403,1347,443]（纵向错位约 350px）", outcome="content_mismatch，待复核"),
            dict(case="Tt03-1-0", experiment="A1-08", observation="ref p1 [205,946,1180,1109] vs pred [216,431,1547,469]（错位约 500px）", outcome="content_mismatch，待复核"),
            dict(case="Tt08-9-0", experiment="A1-08", observation="参考有第 9 题，预测无输出（missing）", outcome="漏题，待复核"),
        ],
    ),
    dict(
        id="BC-17", stage="阶段三·纯 VLM 基线（A1-09）", title="纯 VLM 坐标定位粗糙：题号/题数全对，严格框精度 0/35",
        category="model/vlm", status="open", first_seen="A1-09（3 Task 验证集 / pilot4_v3）",
        solved_in="未解决；A1-10 已验证归一化/反套框/局部放大/思考模式，最佳仍仅 6/35；建议转 VLM 语义 + 图像/OCR 边界细化混合",
        description="deepseek-flash 直接看整页图输出 JSON：35/35 道题数、题号与顺序全部正确，无漏题/多题；但 bbox 系统性粗估/缩水/纵向漂移，A1-09 平均 IoU 0.305；T3 第 7 题漏掉同页第 2 个区域。A1-10 归一化+反套框后 3/35（IoU 0.663，片数 37/37），再叠加局部放大细化 v3_zoom 后 6/35（IoU 0.697，缺墨迹中位 139px）；像素坐标提示与思考模式 0/35。",
        fix="A1-10 验证结果：纯 VLM 无论归一化/提示/局部放大/思考均无法达到 ≤30px 验收（最佳 6/35，放宽到 200px 仅 14/35）；下一步改为 VLM 负责语义切题 + 图像/OCR 算法细化边界。",
        occurrences="A1-09：3 Task/4 页/35 题，严格 0/35，36/37 片，IoU 0.305，6.18s、7,081 tokens、$0.00149；A1-10：v1 3/35（IoU .663，37/37 片）、v2 0/35（.005）、v3_zoom 6/35（.697，139px）、v4 无效（4k 思考耗尽）、v5 0/35（.464）；v6 对照 35/35",
        examples=[
            dict(case="A1-09·T1-5", experiment="A1-09", observation="ref p1 [289,1496,1262,1602] vs pred [280,1420,1420,1500]，IoU 0.02", outcome="严格 content_mismatch；纵向漂移"),
            dict(case="A1-09·T2-11", experiment="A1-09", observation="ref 跨页两片（p1+p2），预测框整体错位，IoU 0", outcome="严格 content_mismatch，缺 54,375px"),
            dict(case="A1-09·T3-7", experiment="A1-09", observation="ref 同页两区域（主框 [105,1491,820,1597] + [881,107,1455,166]），预测仅 1 片 [70,1380,790,1460]", outcome="fragment_count_mismatch + content_mismatch"),
        ],
    ),
    dict(
        id="BC-18", stage="阶段三·候选块 + VLM 分组混合（A1-11）", title="候选残差块附加级联：跨行/跨题的大框",
        category="candidate_generation", status="solved", first_seen="A1-11 v1（候选生成首版）",
        solved_in="A1-11 v2：残差附加只对照原始文本行框判定，不再使用已扩张后的行框",
        description="残差墨迹附着逻辑在扩张后的文本行框上继续判定，形成级联；Task2 的 B27 把第4题选项与第5题题干/选项合成 225px 高的大块，导致 oracle 与 VLM 分组都无法切回 Q4/Q5。",
        fix="残差仅在其高度 ≤1.8×字号且 ink≤3×字号²、并且距原始行框在 0.45W/0.55H 字号内时附加；使用原始行框快照做匹配。",
        occurrences="A1-11 v1：26/35（74.29%）；修复后 v2 29/35（82.86%）、v3 32/35（91.43%）",
        examples=[
            dict(case="A1-11 v1·T2 B27", experiment="A1-11", observation="候选块 B27 覆盖 [122,1655,1306,1880]（应为 Q4 选项 y1655–1694 与 Q5 行 y1718–1880）", outcome="T2 Q4 extra 15649px、Q5 miss 310px；v2 修复后 T2 11/11"),
        ],
    ),
    dict(
        id="BC-19", stage="阶段三·候选块 + VLM 分组混合（A1-11）", title="混合分组后的矩形并集带入 ignored 标题墨迹 / 孤立杂块被 VLM 误归",
        category="geometry", status="solved", first_seen="A1-11 v3（3 Task 验证档）",
        solved_in="A1-12：提示词 v3 过滤孤立无意义杂块（修 Q14）+ 确定性重叠墨迹归属裁剪（修 Q1/Q8）；3 Task 验证档 35/35",
        description="A1-11 v3 严格 32/35；剩余 3 题都在 Task3，分两类根因：Q1 的文本块 B3 与已 ignored 的大题标题 B2 在 y292–295 重叠，矩形并集仍带入标题墨迹 215px；Q8 末块 B53 与下一标题 B54 顶部重叠带入 91px（这两题 VLM 分组本身正确，提示词无法修）；Q14 被 VLM 误收孤立杂块 B79「777」多 113px（语义归属误判）。",
        fix="几何类：按页面墨迹连通域归属（块盒覆盖多数）剔除被 ignored/他题块拥有的墨迹，并将 padding 向被剔除墨迹方向回缩；语义类：提示词明确仅忽略“孤立悬空且文本为无意义数字串/重复符号”的小候选块，同时声明不得仅因区域小或几何重叠而忽略括号/标点/公式碎片。",
        occurrences="A1-11 v3：32/35（91.43%）；A1-12 prompt_v3：33/35（94.29%，只剩 Q1/Q8）；A1-12 prompt_v3+后处理：35/35（100%），Task 3/3，0 bad",
        examples=[
            dict(case="A1-11·T3 Q1", experiment="A1-11 v3", observation="pred [102,289,818,387] vs ref [105,296,820,383]；extra 215px 集中在 y289–295（标题 B2 下缘，VLM 已 ignored B2）", outcome="content_mismatch（主体内容完整，严格 30px 超标）"),
            dict(case="A1-11·T3 Q8", experiment="A1-11 v3", observation="pred [849,163,1571,293] vs ref [854,156,1569,288]；extra 91px 为下一标题 B54 顶部 y289–292", outcome="content_mismatch（miss 3px）"),
            dict(case="A1-11·T3 Q14", experiment="A1-11 v3", observation="pred [844,1514,1572,1653] vs ref [844,1506,1569,1593]；B79「777」(y1625–1649) 被 VLM 归入 Q14，extra 113px", outcome="唯一分组误判；content_mismatch"),
        ],
    ),
    dict(
        id="BC-20", stage="阶段三·候选块 + VLM 分组混合（A1-12）", title="收紧提示词过度过滤：合法小候选块（括号/标点/公式碎片）被误 ignored",
        category="prompt/model", status="solved", first_seen="A1-12 prompt_v2（3 Task 验证档）",
        solved_in="A1-12 prompt_v3：限定仅忽略“与任何题目文本都不构成连续阅读行、孤立悬空且 OCR 文本为无意义数字串/重复符号/疑似污渍”的候选；明确不得仅因区域小或几何重叠而忽略括号、标点、公式碎片",
        description="为修 T3 Q14 的孤立杂块 B79，prompt_v2 加入“与题目无阅读关系、孤立且尺寸很小的一律 ignored”宽泛规则；模型把多个题目内的小候选块（如括号/标点/图形碎片 B4/B5/B11/B12/B31/B32/B41 等）一并 ignored，导致 T3 Q1/Q3/Q4/Q5/Q6 缺墨迹 31–58px，严格从 32/35 降到 29/35。",
        fix="将过滤规则收窄为“文本为无意义数字串/重复符号且孤立悬空、不与题目文本构成连续阅读行”，并显式保护括号/标点/公式碎片/配图；prompt_v3 修复 Q14 且不误伤，33/35。",
        occurrences="A1-12 prompt_v2：29/35（82.86%），6 行 content_mismatch（T3 Q1/Q3/Q4/Q5/Q6/Q8）；prompt_v3：33/35（94.29%），2 行 content_mismatch（仅 Q1/Q8 几何重叠）",
        examples=[
            dict(case="A1-12 prompt_v2·T3 Q1", experiment="A1-12 prompt_v2", observation="B4/B5（Q1 右侧括号图示）被放入 ignored_blocks，Q1 miss 58px", outcome="content_mismatch；prompt_v3 恢复归属后 Q1 miss 0"),
            dict(case="A1-12 prompt_v2·T3 Q3–Q6", experiment="A1-12 prompt_v2", observation="B11/B12/B15/B16/B31/B32/B35/B36/B41 等合法小候选块被误 ignored，Q3–Q6 各 miss 31–58px", outcome="content_mismatch；prompt_v3 恢复后 T3 仅剩 Q1/Q8"),
            dict(case="A1-12 prompt_v2·T3 Q14", experiment="A1-12 prompt_v2", observation="B79「777」被正确放入 ignored_blocks，Q14 修复", outcome="Q14 通过；说明方向正确但规则范围过宽"),
        ],
    ),
    dict(
        id="BC-21", stage="阶段三·外部模型探索（A1-13）", title="OCR 特化 VLM 语义/结构化能力弱：qwen3.5-ocr 分组 27/35、qwen-vl-ocr 分组 4/35 / 纯切题 0/35",
        category="model", status="open", first_seen="A1-13（3 Task 验证档）",
        solved_in="未解决（模型能力边界）：切题语义分组继续用 deepseek-flash；Qwen OCR 仅建议用于文字/公式转写或作为 OCR 候选源",
        description="同一份 A1-11 v3 候选块 + prompt_v3 分组：qwen3.5-ocr 27/35（Task 1/3，T1 偶发 JSON 缺 `}`，跨页/多片段与 T3 多区域分组弱）；qwen-vl-ocr 4/35（重复 block ID、T3 全错配）。纯 VLM 直接切题：qwen3.5-ocr 16/35（Task 0/3，优于 deepseek-flash 6/35 但远低于混合 35/35）；qwen-vl-ocr 0/35（仍输出 rotate_rect 5 元组，不遵循 4 坐标 schema）。",
        fix="定位为 OCR 引擎而非通用 VLM：保留本地候选几何 + deepseek-flash 分组 + 墨迹归属后处理；Qwen3.5-OCR 用于 LaTeX 文本转写（4 页 ≈¥0.03/58s）。",
        occurrences="A1-13：qwen3.5-ocr 分组 27/35、纯切题 16/35；qwen-vl-ocr 分组 4/35、纯切题 0/35；qwen3.5-ocr 候选 + deepseek 分组 30/35（低于本地候选 33/35）",
        examples=[
            dict(case="A1-13·qwen-vl-ocr 纯切题", experiment="A1-13", observation="3 个 Task 均输出 rotate_rect=[cx,cy,w,h,angle] 5 元组而非 4 坐标 bbox", outcome="解析 0/35，模型不适合做坐标切题"),
            dict(case="A1-13·qwen3.5-ocr 分组", experiment="A1-13", observation="T1 JSON 少一个 `}`（修复后 8/8）；T2 10/11、T3 9/16，预测 35 题/36 片", outcome="严格 27/35，低于 deepseek-flash 33/35"),
            dict(case="A1-13·qwen3.5-ocr 纯切题", experiment="A1-13", observation="35 题/35 片，T1 5/8、T2 3/11、T3 8/16，2 题跨页/多片结构错", outcome="严格 16/35（45.71%），优于 deepseek-flash 纯 VLM 最佳 6/35"),
        ],
    ),
    dict(
        id="BC-22", stage="阶段三·候选块 + VLM 分组混合（A1-14）", title="残差图形块跨题合并：Q5 选项公式与 Q6 题干公式被并成同一块 B25",
        category="candidate_generation", status="solved", first_seen="A1-14（5 Task dev 验证档 T4）",
        solved_in="A1-15：改用 qwen3.5-ocr 行识别，Q5 C/D 与 Q6 集合公式成为正常文本块，不再产生跨题残差块；本地 RapidOCR 候选下的空白行拆分方案未实现（A1-14 93/95）",
        description="A1-14 5 Task 最终 93/95；剩余 2 题均在 T4 Q5/Q6：RapidOCR 未识别 Q5 选项 C/D 与 Q6 集合公式，残差聚类膨胀把 Q5 选项（y832–882）与 Q6 题干公式（y901–975）经 18px 空白行（y883–900）桥接成一个大 figure 块 B25 [240,832,814,975]；VLM 整块归 Q5，Q5 extra 2294px，Q6 miss 197px。后处理只能按块归属像素，无法拆块。",
        fix="候选生成：残差图块合并后按内部全宽空白行拆分（高度>3–4 字号时必查）；残差块不得跨越已知题号锚点行（按锚点上方最近空白行截断）；降低膨胀核或聚类后再有约束合并。",
        occurrences="A1-14 本地 OCR 候选 5 Task：T4 Q5（extra 2294px）、T4 Q6（miss 197px）；A1-15 qwen3.5-ocr 候选：T4 Q5/Q6 均通过，5 Task 95/95",
        examples=[
            dict(case="A1-14·T4 Q5", experiment="A1-14", observation="ref [105,733,820,887] vs pred [106,736,819,979]；B25 [240,832,814,975] 被归入 Q5", outcome="content_mismatch extra 2294px"),
            dict(case="A1-14·T4 Q6", experiment="A1-14", observation="ref [105,881,820,1019] vs pred [106,916,799,1018]；B25 占用了 Q6 顶部公式区", outcome="content_mismatch miss 197px"),
        ],
    ),
    dict(
        id="BC-23", stage="阶段三·候选块 + VLM 分组混合（A1-14）", title="中文/加试题号与 schema 冲突：只允许数字导致参考键加试1–4无法直接匹配",
        category="evaluation/schema", status="mitigated", first_seen="A1-14（5 Task dev 验证档 T3 第 3 页）",
        solved_in="评测按 V1 既有约定归一：页面 OCR 文本含“加试”时把该页预测题号 1..4 映射为 加试1..4；后续可在 prompt/schema 支持 加试N",
        description="T3 第 3 页是加试卷，参考题号记作 加试1–加试4；当前 prompt/schema 的 number 仅允许 ^[0-9]{1,2}$，VLM 输出 1–4。几何框实际正确（如 加试1 ref [237,379,1388,502] vs pred [238,383,1384,502]），但原始键匹配判为 4 missing + 4 extra。",
        fix="按 V1 约定对含“加试”标题页面做题号归一（A1-14 group_prompt_v3_addfix / group_prompt_v3_post_addfix）；进一步在 prompt/schema 中支持 加试N 或输出 page-section 语义。",
        occurrences="A1-14：原始键匹配 87/95（未后处理）与 89/95（后处理）；归一后 91/95 与 93/95；T3 归一后 15/15",
        examples=[
            dict(case="A1-14·T3 加试1", experiment="A1-14", observation="ref 加试1 [237,379,1388,502] vs pred number=1 [238,383,1384,502]；原始匹配 missing + extra", outcome="加试编号归一后严格通过"),
        ],
    ),
    dict(
        id="BC-24", stage="阶段三·外部 OCR + 规则切题（A1-16）", title="行框变紧后 v6 boundary 搜索窗够不到 9px 空白带，Q10/Q11 切分线上移",
        category="algorithm", status="open", first_seen="A1-16（5 Task dev T2 p2）",
        solved_in="未解决（建议 boundary 搜索窗自适应到锚点行上缘/最近空白带；保持相对量）",
        description="qwen3.5-ocr 行框更紧：Q10 选项行底 y1651、Q11 锚点行顶 y1661，仅 9px 空白（y1652–1660）；v6 boundary 在锚点上方 0.3×字号（约 12px）就停止搜索，够不到该空白带，只能在 Q10 选项内部选切分线 y1627，Q10 miss 456px、Q11 extra 456px。其余 93 题全对。",
        fix="规则层 general fix：边界搜索范围按“距锚点行最近的空白带”自适应，或扩展搜索窗到锚点行上缘并验证不切墨迹；不得按单题坐标写死。",
        occurrences="A1-16（qwen3.5-ocr + v6 规则）：93/95（97.89%），Task 4/5，2 bad = T2 Q10/Q11",
        examples=[
            dict(case="A1-16·T2 Q10", experiment="A1-16", observation="ref [39,1363,1592,1660] vs pred [55,1367,1581,1627]；底部选项被切掉 456px", outcome="content_mismatch miss 456px"),
            dict(case="A1-16·T2 Q11", experiment="A1-16", observation="ref [39,1665,1592,2150] vs pred [59,1627,1583,2144]；顶部带入 Q10 选项墨迹 456px", outcome="content_mismatch extra 456px"),
        ],
    ),
    dict(
        id="BC-25", stage="阶段三·候选块 + VLM 分组混合（A1-17）", title="9 Task 新暴露：同栏内多区域/左右并列（L 形、文字+电路图）未拆 fragment",
        category="fragment_geometry", status="solved", first_seen="A1-17（9 Task V1：test Task7 Q13/Q14）",
        solved_in="A1-18：像素墨迹归属（对全部他题块）+ 多区域拆分（列空白带切文字/图并列，异物上沿切 L 形）+ padding 防越界；T7 Q13/Q14 通过，9 Task 176/177（程序）、177/177（Q2 人工口径）",
        description="A1-17 最终 174/177（98.31%）、Task 7/9；T7 page2 单栏内 Q14 左侧文字 [153,1929,1088,2139] + 右侧电路图 B66 [1129,1905,1514,2213]，参考拆 2 个 fragment，程序因只按 (page,column) 分组输出一个大矩形 [152,1912,1506,2207]，extra 10543px、IoU 0.492；Q13 为 L 形，参考 [153,1821,1509,1904]+[153,1904,1087,1921]，预测单框 [152,1819,1500,1917] extra 608px、IoU 0.842。VLM 分组本身正确（Q14 含 B66+B67..B73）。",
        fix="fragment 生成：同一 page/column 内按块框 x/y 大空白带聚类（间隙 >2–3 字号或 >页面宽 2–4% 拆开；横向空白+纵向重叠判据，正常换行不拆），支持一题多矩形。",
        occurrences="A1-17：T7 Q13/Q14 fragment_count 1 vs 2，9 Task 174/177；A1-18 修复后 T7 19/19、9 Task 176/177（Task 8/9）",
        examples=[
            dict(case="A1-17·T7 Q14", experiment="A1-17", observation="left text blocks + right circuit B66 merged into one bbox [152,1912,1506,2207]；ref 2 fragments", outcome="content_mismatch extra 10543px，IoU 0.492"),
            dict(case="A1-17·T7 Q13", experiment="A1-17", observation="L-shape ref 2 fragments；single pred bbox [152,1819,1500,1917]", outcome="fragment_count/page_sequence/content_mismatch，extra 608px，IoU 0.842"),
        ],
    ),
    dict(
        id="BC-26", stage="阶段三·OCR 行块 + VLM 分组（A1-30）", title="VLM 分组把独立 OCR 分式/公式小块误归 ignored，后处理涂白导致交付图缺必要公式",
        category="prompt/model", status="mitigated", first_seen="A1-30 electronic_v4 独立测试集首测（T06 Q18）",
        solved_in="A1-31 prompt_v3_2：规则 6 明确保护题内独立数字/分数/根式/上下标/公式小块，只有题外页眉页脚/页码/大题标题/污渍才 ignored；49 Task 回归 998/998 通过，T45-Q18-0（原 T06-Q18-0）B135 已归 Q18、strict0 flag 消失；待全新独立测试集复验",
        description="T06 Q18 第(1)②小问的分式 1/11 被 qwen3.5-ocr 正常识别为独立文字块 B135（bbox [614,348,638,396]），并非 OCR 漏识别；但 deepseek-flash prompt_v3_1 分组将 B135 放入 ignored_blocks，未归给 Q18；后处理把 ignored 块视为非本题墨迹涂白，交付裁图该处空白，judge v2 判 fail / missing_element。",
        fix="待验证：在分组 prompt 明确保护紧贴题目行内文字、语义连续的独立公式/分数/上标小块，不得因文本短小/像数字串而 ignored；或在后处理对紧贴本题保留文字行的小公式 ignored 块做保护。",
        occurrences="A1-30 electronic_v4 首测：10 Task / 204 题，strict0 flag 14、rule pass 190/204；judge v2 13 pass / 1 fail（T6-Q18-0），Task 全通过 9/10",
        examples=[
            dict(case="A1-30·T6-Q18-0", experiment="A1-30（electronic_v4 首测）", observation="OCR 文字块 B135 text='1/11' page=2 bbox=[614,348,638,396]；VLM 放入 ignored_blocks；Q18 block_ids 不含 B135；交付图缺 1/11", outcome="judge v2 fail / missing_element / high（缺失必要公式）"),
        ],
    ),
    dict(
        id="BC-27", stage="阶段三·OCR 行块 + VLM 分组（A1-32）", title="VLM 分组把多行公式的残余 figure 小块跨题误归邻题，后处理涂白导致缺行",
        category="prompt/model", status="open", first_seen="A1-32 electronic_v5 独立测试集首测（T09 Q14）",
        solved_in="未解决；建议分组提示词强调多行公式/大括号内残墨小块必须与相邻公式文字行同题，或在后处理对严格落在本题扩框内且紧贴多行公式带的 figure 块做保护",
        description="T09 Q14 的约束条件为三行大括号公式。qwen3.5-ocr 只返回一条文字行 B79（bbox [845,1038,1565,1062]，text 含三行文本但框仅覆盖中间行）；残余墨迹独立成 figure 块 B78（[1093,1001,1218,1035]，第一行）和 B80（[1093,1064,1197,1103]，第三行）。VLM 分组把 B78 误归给 Q13（Q13=['B77','B78']、Q14=['B79','B80']），后处理按“属于其他题”将其涂白，导致 Q14 缺第一行 3x-2y≤3，judge v2 判 fail / missing_element。根因是 VLM 归属误判，不是 OCR 漏识或候选块缺失。",
        fix="待验证：在分组 prompt 明确多行公式/大括号内残墨小块必须与相邻公式文字行同题；后处理可对严格落在本题扩框内、紧贴本题多行公式带的 figure 小块做保护（注意防止引入邻题内容）。",
        occurrences="A1-32 electronic_v5 首测：10 Task / 218 题，strict0 flag 33、rule pass 185/218；judge v2 32 pass / 1 fail（T9-Q14-0），Task 全通过 9/10",
        examples=[
            dict(case="A1-32·T9-Q14-0", experiment="A1-32（electronic_v5 首测）", observation="OCR B79 文本含三行约束但 bbox 仅中间行；figure B78 y=1001-1035 为第一行；VLM Q13=['B77','B78']、Q14=['B79','B80']；后处理涂白 B78；预测框 [830,999,1581,1143] 内第一行空白", outcome="judge v2 fail / missing_element / high（缺失第一行 3x-2y≤3）"),
        ],
    ),
]


def main():
    doc = dict(
        version="1.0",
        updated_at="2026-12-20",
        scope="项目全阶段（OCR/VLM 转写实验 + OCR+规则切题 A1-02→A1-08）",
        policy=dict(max_examples_per_type=3, note="所有已解决/未解决/标注/评估类 Bad Case 均保留；每类型最多 3 个代表案例"),
        type_count=len(TYPES),
        sample_cap=3,
        types=TYPES,
    )
    assert all(len(t["examples"]) <= 3 for t in TYPES), "examples must be <=3"
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")

    lines = [
        "# Bad Case 类型库（按类型归档，每类最多 3 例）",
        "",
        f"- 版本：{doc['version']}（{doc['updated_at']} 更新）",
        "- 范围：OCR/VLM 转写实验 + OCR+规则切题（A1-02 → A1-08）",
        "- 规则：**所有遇到过的类型都记录（已解决也保留）**；每个类型最多保留 3 个代表案例。",
        "- 机器可读：`project/jsxst/data/bad_cases/library.json`",
        "",
        "| 编号 | 类型 | 阶段 | 状态 | 代表案例（≤3） |",
        "|---|---|---|---|---|",
    ]
    status_cn = {"solved": "已解决", "mitigated": "部分缓解", "open": "未解决", "annotation_issue": "标注问题（不改算法）", "evaluation_policy": "评估口径问题"}
    for t in TYPES:
        cases = "；".join(e["case"] for e in t["examples"])
        lines.append(f"| {t['id']} | {t['title']} | {t['stage']} | {status_cn.get(t['status'], t['status'])} | {cases} |")
    lines.append("")
    for t in TYPES:
        lines += [
            f"## {t['id']} · {t['title']}",
            f"- **阶段**：{t['stage']}",
            f"- **分类/状态**：{t['category']} / {status_cn.get(t['status'], t['status'])}",
            f"- **首次出现**：{t['first_seen']}",
            f"- **解决版本/方式**：{t['solved_in']}",
            f"- **现象与根因**：{t['description']}",
            f"- **处理方案**：{t['fix']}",
            f"- **出现规模**：{t['occurrences']}",
            "- **代表案例（最多 3 个）**：",
        ]
        for e in t["examples"]:
            lines.append(f"  - `{e['case']}`（{e['experiment']}）：{e['observation']} → {e['outcome']}")
        lines.append("")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines), encoding="utf8")
    print("types", len(TYPES), "examples", sum(len(t["examples"]) for t in TYPES))
    print("wrote", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
