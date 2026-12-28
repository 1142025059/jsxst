"""Read-only detail metadata for strategy cards (workflow stages + active prompts).

Everything returned here is derived from the same strategy registry and prompt
files the workflow runner actually uses, so the strategy-detail modal cannot
drift from the live pipeline.
"""
from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import STRATEGIES, missing_credentials
from .strategies.workflow import GROUP_PROMPT_FILE
from .strategies.workflow2 import LINE_PROMPT_FILE as WORKFLOW2_LINE_PROMPT_FILE
from .strategies.workflow2 import QUESTION_PROMPT_FILE as WORKFLOW2_QUESTION_PROMPT_FILE
from .strategies.workflow_pipeline import ARBITER_PROMPT_FILE, CLEAN_PROMPT_FILE

# Prompt descriptors are paired with the exact file constants imported by the runner.
_WORKFLOW_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "grouping",
        "title": "语义分组提示词",
        "role": "分类 VLM · 语义分组",
        "short_role": "分类 VLM",
        "stage_id": "grouping",
        "model": "deepseek-flash",
        "path": GROUP_PROMPT_FILE,
        "description": "把候选块按题目分组：输出每道题的 block_ids 与 ignored_blocks；是当前“分类 VLM”实际使用的提示词。",
        "placeholders": ["{{N}}", "{{SCHEMA}}", "{{TABLE}}"],
    },
    {
        "id": "clean",
        "title": "逐题清洗提示词",
        "role": "清洗 VLM · 逐题清洗",
        "short_role": "清洗 VLM",
        "stage_id": "clean",
        "model": "deepseek-flash",
        "path": CLEAN_PROMPT_FILE,
        "description": "在每道题的清洗视图上逐块核对：输出 remove_block_ids 与 adopt_block_ids；是当前“清洗 VLM”实际使用的提示词。",
        "placeholders": ["{num}", "{lines}"],
    },
    {
        "id": "ownership_arbiter",
        "title": "跨题归属仲裁提示词",
        "role": "归属仲裁 VLM · 跨题冲突",
        "short_role": "归属仲裁 VLM",
        "stage_id": "ownership",
        "model": "deepseek-flash",
        "path": ARBITER_PROMPT_FILE,
        "description": "多个题目同时主张同一块时，在原页局部图上逐块裁定唯一归属（A/B… 或 none）。",
        "placeholders": ["{options_desc}", "{blocks_desc}"],
    },
]

_WORKFLOW2_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "question_regions",
        "title": "题目区域识别提示词",
        "role": "OCR VLM · 直接题目框识别",
        "short_role": "题目框识别",
        "stage_id": "regions",
        "model": "qwen3.5-ocr",
        "path": WORKFLOW2_QUESTION_PROMPT_FILE,
        "description": "直接把整页试卷图片交给 qwen3.5-ocr，要求返回每道题的边界框；允许同一道题拆成多个框，也允许模型把相邻题合并后再由规则拆分。",
        "placeholders": [],
    },
    {
        "id": "line_localization",
        "title": "文字行定位提示词",
        "role": "OCR VLM · 行定位",
        "short_role": "行定位",
        "stage_id": "lines",
        "model": "qwen3.5-ocr",
        "path": WORKFLOW2_LINE_PROMPT_FILE,
        "description": "定位每页文字行（bbox + text），只用于识别大题标题行与题号锚点，不参与分组/清洗。",
        "placeholders": [],
    },
]

_WORKFLOW2_STAGES: list[dict[str, Any]] = [
    {
        "id": "regions",
        "index": 1,
        "name": "题目区域直接识别",
        "kind": "vlm",
        "executor": "模型",
        "model": "qwen3.5-ocr",
        "module": "service/app/strategies/workflow2.py",
        "input": "试卷页面图片",
        "output": "每页原始题目边界框（bbox_2d，0-1000 归一化坐标）",
        "description": "用用户给定的题目区域识别提示词直接调用 qwen3.5-ocr，不做候选块构建、VLM 分组或清洗；同题多框原样保留。",
        "prompt_id": "question_regions",
    },
    {
        "id": "lines",
        "index": 2,
        "name": "文字行定位",
        "kind": "vlm",
        "executor": "模型",
        "model": "qwen3.5-ocr",
        "module": "scripts/A1-75/call_qwen_lines.py",
        "input": "试卷页面图片",
        "output": "每页文字行（bbox + text）",
        "description": "只用于定位“一、选择题 / 二、填空题 / 三、解答题”等大题标题，以及题号锚点（如“11.”、“12.”）来拆分被合并的题框、归并无锚点片段。",
        "prompt_id": "line_localization",
    },
    {
        "id": "postprocess",
        "index": 3,
        "name": "标题裁剪与多框规则归并",
        "kind": "rule",
        "executor": "规则",
        "model": None,
        "module": "service/app/strategies/workflow2.py",
        "input": "原始题目框 + 行定位结果",
        "output": "裁剪/拆分/归并后的题目片段",
        "description": "裁掉框顶的大题标题；一个框内出现多个题号锚点时按视觉行间隙拆分；无锚点片段按分栏阅读顺序归给前一个题号；按题号汇总同题多片段（支持跨页延续）。",
        "prompt_id": None,
    },
    {
        "id": "delivery",
        "index": 4,
        "name": "片段与裁图交付",
        "kind": "rule",
        "executor": "规则",
        "model": None,
        "module": "service/app/runner.py",
        "input": "每题片段 bbox",
        "output": "题目片段、每题堆叠裁图",
        "description": "按片段坐标生成最终交付结果；同一道题的多个片段在界面中保留为同一题的多框并按顺序堆叠裁图。",
        "prompt_id": None,
    },
]

_WORKFLOW_STAGES: list[dict[str, Any]] = [
    {
        "id": "ocr",
        "index": 1,
        "name": "OCR 行定位",
        "kind": "model",
        "executor": "模型",
        "model": "qwen3.5-ocr",
        "module": "scripts/A1-64/extract_qwen35_ocr.py",
        "input": "试卷页面图片",
        "output": "每页 OCR 行（bbox + 文本）",
        "description": "全页行级 OCR；开启 OCR 分块加速时，文字密集页按空白栏缝/行切块并行识别，再合并坐标与文本。",
        "prompt_id": None,
    },
    {
        "id": "candidates",
        "index": 2,
        "name": "候选块构建",
        "kind": "rule",
        "executor": "规则",
        "model": None,
        "module": "workflow_pipeline.build_candidates_no_columns",
        "input": "原页 + OCR 行",
        "output": "文本块 + 残余墨迹连通域 figure 块 + 候选标注图 pageN_annot.jpg",
        "description": "每条 OCR 行独立成文字块，残余墨迹连通域独立成 figure 块；标注图（原页叠框+编号）就是后续分组 VLM 实际收到的图片输入。",
        "prompt_id": None,
    },
    {
        "id": "grouping",
        "index": 3,
        "name": "语义分组（分类 VLM）",
        "kind": "vlm",
        "executor": "VLM",
        "model": "deepseek-flash",
        "module": "scripts/A1-64/run_grouping_v32.py",
        "input": "每页候选标注图 + 候选块清单（ID / 页码 / 类型 / bbox / OCR 文本）",
        "output": "questions[].block_ids + ignored_blocks",
        "description": "判断每个候选块属于哪道题或应忽略；输出每道题的 block_ids 与 ignored_blocks。thinking 随运行配置，默认关闭。",
        "prompt_id": "grouping",
    },
    {
        "id": "clean",
        "index": 4,
        "name": "逐题 VLM 清洗",
        "kind": "vlm",
        "executor": "VLM",
        "model": "deepseek-flash",
        "module": "workflow_pipeline.run_clean_no_columns",
        "input": "每道题的清洗视图 + 候选块清单（含邻接扩展候选）",
        "output": "remove_block_ids + adopt_block_ids",
        "description": "逐题调用清洗 VLM 核对候选块：移除明确属于其他题的内容（remove）或认领被漏归属的本题内容（adopt）。thinking 随运行配置，默认关闭。",
        "prompt_id": "clean",
    },
    {
        "id": "ownership",
        "index": 5,
        "name": "唯一归属解析与跨题仲裁",
        "kind": "mixed",
        "executor": "规则 + VLM",
        "model": "deepseek-flash（仅冲突组）",
        "module": "workflow_pipeline.resolve_ownership",
        "input": "分组结果 + 逐题清洗结果",
        "output": "每块唯一归属（ownership ledger）+ 冲突仲裁记录",
        "description": "规则账本汇总各题主张并解析唯一归属；若多个题目同时主张同一块，则把争议组送交仲裁 VLM 逐块裁定。",
        "prompt_id": "ownership_arbiter",
    },
    {
        "id": "delivery",
        "index": 6,
        "name": "最终交付构建",
        "kind": "rule",
        "executor": "规则",
        "model": None,
        "module": "workflow_pipeline.build_final_delivery",
        "input": "唯一归属结果 + 最终保留块",
        "output": "题目片段 bbox、清洗图、最终裁图、clean/predictions.json",
        "description": "按最终保留块重算每道题的片段框与扩框，精确涂白非法墨迹，生成最终交付裁图与题目结果。",
        "prompt_id": None,
    },
    {
        "id": "audit",
        "index": 7,
        "name": "跨题重叠只读审计",
        "kind": "rule",
        "executor": "规则",
        "model": None,
        "module": "workflow_pipeline.apply_global_duplicate_cleanup",
        "input": "clean/predictions.json 的最终片段",
        "output": "跨题重叠审计记录（不修改预测与裁图）",
        "description": "只读检查最终题目片段之间是否存在重叠，并记录审计结果；不会反向擦除或改写上游决策。",
        "prompt_id": None,
    },
]

_TENCENT_STAGES: list[dict[str, Any]] = [
    {
        "id": "submit",
        "index": 1,
        "name": "提交异步切题任务",
        "kind": "external",
        "executor": "腾讯云 API",
        "model": "腾讯云试卷切题 QuestionSplitJob",
        "module": "service/app/strategies/tencent_async.py",
        "input": "试卷文件 / 页面图片",
        "output": "QuestionSplitJob JobId",
        "description": "调用 SubmitQuestionSplitJob 提交异步试卷切题任务；按页计费。",
        "prompt_id": None,
    },
    {
        "id": "poll",
        "index": 2,
        "name": "轮询切题结果",
        "kind": "external",
        "executor": "腾讯云 API",
        "model": "腾讯云试卷切题 QuestionSplitJob",
        "module": "service/app/strategies/tencent_async.py",
        "input": "JobId",
        "output": "Question[].ResultList[].Coord 原始片段",
        "description": "调用 DescribeQuestionSplitJob 轮询并获取原始结果列表。",
        "prompt_id": None,
    },
    {
        "id": "normalize",
        "index": 3,
        "name": "片段合并与题号重排",
        "kind": "rule",
        "executor": "规则",
        "model": None,
        "module": "service/app/strategies/tencent_async.py",
        "input": "原始 Question[] / ResultList[]",
        "output": "归一化后的题目与多片段坐标",
        "description": "同一 ResultList 内多个 Coord 合并为同一题多片段；展开空嵌套容器；合并重复/仅选项碎片；按切题顺序统一编号 1..N。",
        "prompt_id": None,
    },
    {
        "id": "delivery",
        "index": 4,
        "name": "最终交付",
        "kind": "rule",
        "executor": "规则",
        "model": None,
        "module": "service/app/strategies/tencent_async.py",
        "input": "归一化题目与片段坐标",
        "output": "题目片段 bbox、裁图、最终 predictions",
        "description": "按归一化后的片段坐标生成交付结果；不做扩框/涂白等额外后处理。",
        "prompt_id": None,
    },
]

_ALIYUN_CUT_STAGES: list[dict[str, Any]] = [
    {
        "id": "publish_image",
        "index": 1,
        "name": "页面图片公网化",
        "kind": "external",
        "executor": "阿里云 OSS",
        "model": None,
        "module": "service/app/strategies/aliyun_cut.py",
        "input": "页面预览 JPEG",
        "output": "临时签名 URL（或 JSXST_PUBLIC_BASE_URL /media 地址）",
        "description": "CutQuestions 只接受公网图片 URL：优先上传阿里云 OSS 生成 600s 签名 URL，调用结束即删除对象；未配置 OSS 时可用 JSXST_PUBLIC_BASE_URL 指向本服务的 /media。",
        "prompt_id": None,
    },
    {
        "id": "cut",
        "index": 2,
        "name": "调用 CutQuestions 切题",
        "kind": "external",
        "executor": "阿里云百炼 API",
        "model": "EduTutor CutQuestions（2025-07-07）",
        "module": "service/app/strategies/aliyun_cut.py",
        "input": "页面图片 URL（每页 1 次调用，5 QPS 限流）",
        "output": "questions[]：pos_list 多边形 + info 结构化信息",
        "description": "同步 POST /service/cutApi：struct=true、extract_images=false；返回 data 为 JSON 字符串，含每题 pos_list（8 元组四边形，可多个）与题干/选项/图示/答案/子题及其坐标。",
        "prompt_id": None,
    },
    {
        "id": "normalize",
        "index": 3,
        "name": "坐标归一化与题号重排",
        "kind": "rule",
        "executor": "规则",
        "model": None,
        "module": "service/app/strategies/aliyun_cut.py",
        "input": "questions[].pos_list + info",
        "output": "归一化后的题目与多片段坐标",
        "description": "每个 pos_list 四边形转轴对齐 bbox 并归一化（自动识别像素/归一化坐标系，可用 ALIYUN_CUT_COORD_SPACE 覆盖）；同题多个 pos_list 保留为多个片段；题干+选项+子题拼为 text，答案单列；题号按返回顺序 1..N。",
        "prompt_id": None,
    },
    {
        "id": "delivery",
        "index": 4,
        "name": "最终交付",
        "kind": "rule",
        "executor": "规则",
        "model": None,
        "module": "service/app/strategies/aliyun_cut.py",
        "input": "归一化题目与片段坐标",
        "output": "题目片段 bbox、裁图、最终 predictions",
        "description": "按归一化后的片段坐标生成交付结果；不做扩框/涂白等额外后处理。",
        "prompt_id": None,
    },
]


_STRATEGY_WORKFLOWS: dict[str, dict[str, Any]] = {
    "aliyun_cut": {
        "stages": _ALIYUN_CUT_STAGES,
        "models": [{"role": "试卷切题", "model": "阿里云百炼 EduTutor CutQuestions"}],
        "prompts": [],
    },
    "workflow2": {
        "stages": _WORKFLOW2_STAGES,
        "models": [
            {"role": "题目区域识别", "model": "qwen3.5-ocr"},
            {"role": "文字行定位", "model": "qwen3.5-ocr"},
        ],
        "prompts": _WORKFLOW2_PROMPTS,
    },
    "workflow_7bad": {
        "stages": _WORKFLOW_STAGES,
        "models": [
            {"role": "OCR 行定位", "model": "qwen3.5-ocr"},
            {"role": "分类 VLM（语义分组）", "model": "deepseek-flash"},
            {"role": "清洗 VLM（逐题清洗）", "model": "deepseek-flash"},
            {"role": "归属仲裁 VLM（跨题冲突）", "model": "deepseek-flash"},
        ],
        "prompts": _WORKFLOW_PROMPTS,
    },
    "tencent_async": {
        "stages": _TENCENT_STAGES,
        "models": [{"role": "试卷切题", "model": "腾讯云试卷切题 QuestionSplitJob"}],
        "prompts": [],
    },
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _prompt_payload(spec: dict[str, Any]) -> dict[str, Any]:
    path = Path(spec["path"])
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        text = ""
    try:
        updated_ts = path.stat().st_mtime
        updated_at = datetime.fromtimestamp(updated_ts).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        updated_at = ""
    digest = _sha256_text(text)
    try:
        rel = str(path.resolve().relative_to(Path(__file__).resolve().parent.parent.parent))
    except Exception:
        rel = str(path)
    return {
        "id": spec["id"],
        "title": spec["title"],
        "role": spec["role"],
        "short_role": spec.get("short_role") or spec["role"],
        "stage_id": spec.get("stage_id"),
        "model": spec.get("model"),
        "path": rel.replace("\\", "/"),
        "filename": path.name,
        "chars": len(text),
        "lines": len(text.splitlines()),
        "sha256": digest,
        "sha256_short": digest[:12],
        "updated_at": updated_at,
        "placeholders": list(spec.get("placeholders") or []),
        "description": spec.get("description") or "",
        "content": text,
        "available": path.is_file(),
    }


def get_strategy_detail(strategy_id: str) -> dict[str, Any] | None:
    strategy = STRATEGIES.get(strategy_id)
    if not strategy:
        return None
    missing = missing_credentials(strategy_id)
    workflow = _STRATEGY_WORKFLOWS.get(strategy_id) or {
        "stages": [],
        "models": [],
        "prompts": [],
    }
    prompts = [_prompt_payload(spec) for spec in workflow.get("prompts", [])]
    prompt_by_stage = {p.get("stage_id"): p.get("id") for p in prompts if p.get("stage_id")}
    stages = []
    for raw in workflow.get("stages", []):
        stage = {k: v for k, v in raw.items() if k != "prompt_id"}
        pid = raw.get("prompt_id") or prompt_by_stage.get(raw.get("id"))
        stage["prompt_id"] = pid
        stages.append(stage)
    return {
        **strategy,
        "available": len(missing) == 0,
        "missing_env": missing,
        "workflow": {
            "stages": stages,
            "models": workflow.get("models", []),
        },
        "prompts": prompts,
    }