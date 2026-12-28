"""Application configuration and credential helpers for jsxst service."""
from __future__ import annotations

import os
import sys
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = SERVICE_DIR.parent
DATA_DIR = Path(os.environ.get("JSXST_DATA_DIR", SERVICE_DIR / "data")).resolve()
DB_PATH = Path(os.environ.get("JSXST_DB_PATH", DATA_DIR / "jsxst.db")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
RUN_DIR = DATA_DIR / "runs"
FRONTEND_DIR = SERVICE_DIR / "app" / "static"

# Runtime/deployment profile. Local defaults require no external middleware;
# production deployments can swap adapters behind the same interfaces.
APP_PROFILE = os.environ.get("JSXST_PROFILE", "local").strip().lower() or "local"
BLOB_BACKEND = os.environ.get("JSXST_BLOB_BACKEND", "local").strip().lower() or "local"
QUEUE_BACKEND = os.environ.get("JSXST_QUEUE_BACKEND", "sqlite").strip().lower() or "sqlite"
DB_BACKEND = os.environ.get("JSXST_DB_BACKEND", "sqlite").strip().lower() or "sqlite"

# Worker loop / lease settings.
WORKER_POLL_SECONDS = max(0.2, float(os.environ.get("JSXST_WORKER_POLL_SECONDS", "1.0")))
WORKER_HEARTBEAT_SECONDS = max(1.0, float(os.environ.get("JSXST_WORKER_HEARTBEAT_SECONDS", "10.0")))
WORKER_STALE_SECONDS = max(30.0, float(os.environ.get("JSXST_WORKER_STALE_SECONDS", "60.0")))
WORKER_MAX_ATTEMPTS = max(1, int(os.environ.get("JSXST_WORKER_MAX_ATTEMPTS", "3")))
# Number of workflow/general runs one worker process may execute concurrently.
# Remote OCR/VLM calls dominate wall time, so one process can safely wait on many
# runs at once; local CPU-heavy stages are still bounded by this slot count.
WORKER_CONCURRENCY = min(64, max(1, int(os.environ.get("JSXST_WORKER_CONCURRENCY", "10"))))
# Tencent async question-split is strictly serial.  It uses an isolated worker lane
# and a database-level single-runner guard; do not make this configurable.
TENCENT_WORKER_CONCURRENCY = 1

# ---------- pricing (public list prices, used for unified cost reporting) ----------
TENCENT_PRICE_PER_PAGE_CNY = 0.24  # Tencent Cloud OCR question split, postpaid list price
QWEN_INPUT_PER_M_CNY = 0.5  # qwen3.5-ocr estimate used in A1-15
QWEN_OUTPUT_PER_M_CNY = 2.0
DEEPSEEK_CACHE_HIT_PER_M_CNY = 0.04  # 人民币高峰价（低峰 5 折）
DEEPSEEK_CACHE_MISS_PER_M_CNY = 2.0
DEEPSEEK_OUTPUT_PER_M_CNY = 8.0

PRICING_ROWS = [
    {
        "model": "腾讯云试卷切题 OCR",
        "billing": "按页",
        "price": f"¥{TENCENT_PRICE_PER_PAGE_CNY:g} / 页",
        "note": "后付费刊例价，不扣减免费资源包",
    },
    {
        "model": "阿里云百炼试卷切题 CutQuestions",
        "billing": "按页（公测免费）",
        "price": "公测免费：1000 次/天/账号",
        "note": "阿里云百炼 EduTutor 公测阶段免费（单账号单接口每天 1000 次、5 QPS）；商用价格以阿里云官方为准",
    },
    {
        "model": "qwen3.5-ocr",
        "billing": "按 token",
        "price": f"输入 ¥{QWEN_INPUT_PER_M_CNY:g}/M；输出 ¥{QWEN_OUTPUT_PER_M_CNY:g}/M",
        "note": "DashScope 估算价",
    },
    {
        "model": "deepseek-flash",
        "billing": "按 token",
        "price": (
            f"高峰：缓存命中 ¥{DEEPSEEK_CACHE_HIT_PER_M_CNY:g}/M；"
            f"未命中 ¥{DEEPSEEK_CACHE_MISS_PER_M_CNY:g}/M；"
            f"输出 ¥{DEEPSEEK_OUTPUT_PER_M_CNY:g}/M"
        ),
        "note": (
            "高峰时段：北京时间周一至周五 9:00–12:00、14:00–18:00（不含法定节假日）；"
            "其余时段含周末及法定节假日全天为空闲时段，空闲价 5 折："
            "缓存命中 ¥0.02/M；未命中 ¥1/M；输出 ¥4/M"
        ),
    },
]

STRATEGIES = {
    "tencent_async": {
        "id": "tencent_async",
        "name": "腾讯云异步试卷切题",
        "description": "腾讯云 OCR SubmitQuestionSplitJob / DescribeQuestionSplitJob；同一 ResultList 内的多 Coord 合并为一道题的多片段；空的嵌套 Question[].ResultList 外层容器自动展开为子题并重归属图示，非空父题合并子题文本；重叠的重复/仅选项碎片合并到所属题；题号按切题顺序 1..N 编号，不做扩框/涂白等额外后处理。",
        "cost_hint": "按页计费，刊例价 ¥0.24/页；首次开通可能有 1,000 页共享免费包，实际现金可能为 0。",
    },
    "workflow_7bad": {
        "id": "workflow_7bad",
        "name": "切题工作流",
        "description": "qwen3.5-ocr 全页行级 OCR → 不分栏候选块与伪图示过滤 → deepseek-flash 语义分组（分类 VLM）→ 逐题 VLM 清洗（清洗 VLM）→ 唯一归属解析与跨题冲突仲裁 → 最终片段/裁图交付 → 跨题重叠只读审计。",
        "cost_hint": "按页计费：qwen3.5-ocr 按 token 估算（输入 ¥0.5/M、输出 ¥2/M）；deepseek-flash 分组、清洗与冲突仲裁按 token 估算。",
        "config_fields": [
            {
                "key": "deepseek_disable_thinking",
                "label": "关闭 DeepSeek 思考模式",
                "type": "checkbox",
                "default": True,
                "hint": "默认勾选：分组与清洗阶段关闭 deepseek-flash thinking，响应更快、推理 token 更少。仅用于实验时可取消勾选开启全局 thinking。",
            },
            {
                "key": "ocr_split_accel",
                "label": "开启 OCR 分块加速",
                "type": "checkbox",
                "default": False,
                "hint": "文字密集页按空白栏缝切纵向栏、再按空白行切块并行 OCR，支持两栏/三栏页面，再合并坐标与文本；找不到安全空白带时自动回退整页 OCR。",
            },
        ],
    },
"workflow2": {
        "id": "workflow2",
        "name": "切题工作流2",
        "description": "qwen3.5-ocr 直接识别每页题目区域（允许同题多框）→ qwen3.5-ocr 行定位 → 规则后处理：裁掉“一、选择题 / 二、填空题 / 三、解答题”等大题标题，按题号锚点拆分被合并的相邻题，并按题号锚点+阅读顺序把同题多框归并为一道题 → 片段/裁图交付。不调用 deepseek/VLM 分组清洗。",
        "cost_hint": "按页计费：每页调用 qwen3.5-ocr 2 次（题目框识别 + 行定位），按 token 估算（输入 ¥0.5/M、输出 ¥2/M）。",
        "config_fields": [],
    },
    "aliyun_cut": {
        "id": "aliyun_cut",
        "name": "阿里云百炼试卷切题",
        "description": "阿里云百炼 EduTutor CutQuestions 同步单页接口：每页预览图上传阿里云 OSS 生成临时签名 URL（或经 JSXST_PUBLIC_BASE_URL 暴露 /media），提交 CutQuestions 返回每道题的 pos_list 多边形坐标框与结构化题干/选项/答案/子题；同题多个 pos_list 展开为多个片段，题号按返回顺序 1..N 编号，不做扩框/涂白等后处理。",
        "cost_hint": "公测阶段免费：单账号单接口 1000 次/天、5 QPS；每页 1 次调用（单页图片，一页一次）。",
        "config_fields": [],
    },
    "agent_react": {
        "id": "agent_react",
        "name": "切题 ReAct Agent",
        "description": "先把每页原图和 qwen3.5-ocr 题目区域识别结果作为第一轮输入，交给 deepseek-flash 控制器按 Thought→Action→Observation 循环自主检查、调用 OCR/局部裁剪/渲染/候选修改等工具，直到模型调用 finish 提交最终题目框；不做固定规则后处理。",
        "cost_hint": "每页先调用 qwen3.5-ocr 题目区域识别 1 次，之后 Agent 可按需调用 qwen3.5-ocr 行定位/区域重识别，并由 deepseek-flash 进行多轮视觉工具决策（按 token 计费）。",
        "config_fields": [],
    },
}

TENCENT_SID_NAMES = ("TENCENTCLOUD_SECRET_ID", "TENCENT_SECRET_ID", "TC_SECRET_ID")
TENCENT_KEY_NAMES = ("TENCENTCLOUD_SECRET_KEY", "TENCENT_SECRET_KEY", "TC_SECRET_KEY")
TENCENT_REGION_NAMES = ("TENCENTCLOUD_REGION", "TENCENT_REGION")

# Aliyun Bailian EduTutor CutQuestions + temporary public image hosting.
ALIYUN_AK_NAMES = ("ALIBABA_CLOUD_ACCESS_KEY_ID", "ALIYUN_ACCESS_KEY_ID")
ALIYUN_SK_NAMES = ("ALIBABA_CLOUD_ACCESS_KEY_SECRET", "ALIYUN_ACCESS_KEY_SECRET")
ALIYUN_WORKSPACE_NAMES = ("BAILIAN_WORKSPACE_ID", "DASHSCOPE_WORKSPACE_ID")
ALIYUN_OSS_BUCKET_NAMES = ("ALIYUN_OSS_BUCKET", "ALIBABA_CLOUD_OSS_BUCKET")
ALIYUN_OSS_ENDPOINT_NAMES = ("ALIYUN_OSS_ENDPOINT",)
ALIYUN_OSS_PREFIX_NAMES = ("ALIYUN_OSS_PREFIX",)
ALIYUN_OSS_AK_NAMES = ("ALIYUN_OSS_ACCESS_KEY_ID",)
ALIYUN_OSS_SK_NAMES = ("ALIYUN_OSS_ACCESS_KEY_SECRET",)
ALIYUN_PUBLIC_BASE_NAMES = ("JSXST_PUBLIC_BASE_URL",)
ALIYUN_CUT_COORD_SPACE_NAMES = ("ALIYUN_CUT_COORD_SPACE",)


def _read_windows_env(name: str) -> str | None:
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
            return str(value) if value else None
    except Exception:
        return None


def get_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    for name in names:
        value = _read_windows_env(name)
        if value:
            return value
    return None


def ensure_runtime_env() -> None:
    """Load known credentials from Windows user env into process env if absent.

    Values are never logged or persisted by the application.
    """
    for names in (
        TENCENT_SID_NAMES,
        TENCENT_KEY_NAMES,
        TENCENT_REGION_NAMES,
        ("DASHSCOPE_API_KEY", "QWEN_API_KEY"),
        ("DEEPSEEK_API_KEY",),
        ALIYUN_AK_NAMES,
        ALIYUN_SK_NAMES,
        ALIYUN_WORKSPACE_NAMES,
        ALIYUN_OSS_BUCKET_NAMES,
        ALIYUN_OSS_ENDPOINT_NAMES,
        ALIYUN_OSS_PREFIX_NAMES,
        ALIYUN_OSS_AK_NAMES,
        ALIYUN_OSS_SK_NAMES,
        ALIYUN_PUBLIC_BASE_NAMES,
        ALIYUN_CUT_COORD_SPACE_NAMES,
    ):
        value = get_env(*names)
        if value:
            for name in names:
                os.environ.setdefault(name, value)


def missing_credentials(strategy: str) -> list[str]:
    missing: list[str] = []
    if strategy == "tencent_async":
        if not get_env(*TENCENT_SID_NAMES):
            missing.append("TENCENTCLOUD_SECRET_ID")
        if not get_env(*TENCENT_KEY_NAMES):
            missing.append("TENCENTCLOUD_SECRET_KEY")
    elif strategy == "workflow_7bad":
        if not get_env("DASHSCOPE_API_KEY", "QWEN_API_KEY"):
            missing.append("DASHSCOPE_API_KEY")
        if not get_env("DEEPSEEK_API_KEY"):
            missing.append("DEEPSEEK_API_KEY")
    elif strategy == "workflow2":
        if not get_env("DASHSCOPE_API_KEY", "QWEN_API_KEY"):
            missing.append("DASHSCOPE_API_KEY")
    elif strategy == "aliyun_cut":
        if not get_env(*ALIYUN_AK_NAMES):
            missing.append("ALIBABA_CLOUD_ACCESS_KEY_ID")
        if not get_env(*ALIYUN_SK_NAMES):
            missing.append("ALIBABA_CLOUD_ACCESS_KEY_SECRET")
        if not get_env(*ALIYUN_WORKSPACE_NAMES):
            missing.append("BAILIAN_WORKSPACE_ID")
        if not get_env(*ALIYUN_OSS_BUCKET_NAMES) and not get_env(*ALIYUN_PUBLIC_BASE_NAMES):
            missing.append("ALIYUN_OSS_BUCKET")
    elif strategy == "agent_react":
        if not get_env("DASHSCOPE_API_KEY", "QWEN_API_KEY"):
            missing.append("DASHSCOPE_API_KEY")
        if not get_env("DEEPSEEK_API_KEY"):
            missing.append("DEEPSEEK_API_KEY")
    return missing


def ensure_dirs() -> None:
    for path in (DATA_DIR, UPLOAD_DIR, RUN_DIR, FRONTEND_DIR):
        path.mkdir(parents=True, exist_ok=True)


# Ensure the legacy scripts use the same Python interpreter when imported in-process.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))