# service · 试卷切题工作台（FastAPI + SQLite + 静态前端）

> 总入口见 [`../README.md`](../README.md)。本目录提供一个可直接运行的轻量前端/后端服务：上传试卷任务、按顺序管理多文件、选择策略解析题目、查看定位框与裁剪图，并统计每次解析的耗时、外部调用次数与预估成本。

## 快捷启动（桌面一键打开）

项目根目录提供与 notebook 类似的启动方式：

- `launch.vbs`：后台静默执行 `dev.bat start`，等待 `http://127.0.0.1:8001/api/health` 就绪后，用默认浏览器打开页面。
- `dev.ps1 start|stop|status|restart`：管理本项目的 uvicorn 进程（仅匹配 `--port 8001`，不会影响 notebook 的 8000 服务），日志在 `service/data/uvicorn.log` / `uvicorn.err.log`。
- `dev.bat`：双击/命令行入口，转发到 `dev.ps1`。
- 桌面快捷方式：目标为 `wscript.exe "<项目根>\launch.vbs"`，图标使用 `service/app/static/favicon.ico`。

## 快速启动

```powershell
# 在 project/jsxst 目录下
.\.venv\Scripts\python.exe -m uvicorn app.main:app `
  --app-dir service --host 127.0.0.1 --port 8001
```

打开 <http://127.0.0.1:8001>。

- 依赖见 [`requirements.txt`](requirements.txt)。
- 首次启动自动创建 `service/data/jsxst.db`、`service/data/uploads/`、`service/data/runs/`；这些运行时数据已被 `.gitignore` 忽略，不会提交。
- 也支持环境变量覆盖数据目录：`JSXST_DATA_DIR`、`JSXST_DB_PATH`。

## 必需的 API 凭据（仅通过环境变量提供，不写入仓库/日志/数据库）

| 策略 | 环境变量 |
|---|---|
| 腾讯云异步试卷切题 | `TENCENTCLOUD_SECRET_ID`、`TENCENTCLOUD_SECRET_KEY`（可选 `TENCENTCLOUD_REGION`，默认 `ap-guangzhou`） |
| 切题工作流 | `DASHSCOPE_API_KEY`（调用 `qwen3.5-ocr`）、`DEEPSEEK_API_KEY`（调用 `deepseek-flash`） |

服务会先读进程环境变量；在 Windows 本地运行时也会尝试读取当前用户环境变量（不落盘、不返回前端）。前端只显示策略是否可用以及缺失的变量名。

## 功能

1. **任务上传**
   - 一个 Task 可上传多张图片或 PDF，文件按上传顺序保存；
   - PDF 逐页渲染为预览页，图片统一转为 JPEG 预览（最长宽 1600px）；
   - 文件可上下移动调整顺序，页面全局页序与文件区间同步更新。
2. **解析策略**
   - `tencent_async`：腾讯云 OCR `SubmitQuestionSplitJob` / `DescribeQuestionSplitJob`。
     - 将任务的有序页面合成为一个多页 PDF 提交；
     - **只做一条轻量规则**：同一个 `ResultList` 中的多个 `Coord` 按其 `CoordPageIndex` 合并为同一道题的多个片段（覆盖跨栏/跨页）；不做扩框、空白涂白、孤儿合并等额外后处理；空文本整题条目原样保留。
     - 提交接口不自动重试，避免重复计费；同一 `JobId` 轮询查询不计费。
   - `workflow_7bad`：`scripts/A1-64` 切题工作流（judge v2 五套评估集综合通过率 99.66%，当前工作流最好版本）。
     - `qwen3.5-ocr` 行级 OCR → 本地候选块与伪图示过滤 → `deepseek-flash` thinking 语义分组 → 规则扩框 + `deepseek-flash` 全块 VLM 清洗；
     - 每次运行使用独立工作目录 `service/data/runs/run_<id>/workflow`，不会覆盖历史结果。
   - `agent_vision`：Agent 视觉提取（纯图片 + 本地墨迹投影带工具，不调用 OCR/不读参考标注）。
     - 本地 Python 计算每页墨迹投影带并画出带编号的标注原图 → `deepseek-flash` 逐页视觉 Agent 分类题目/大题标题/续片/页眉页脚，选择墨迹带范围 → 本地按 Agent 选择转 bbox 并跨页合并续片；
     - 页级请求并行，仅在题号不连续/重复时追加一次 Agent 自检修正调用；不做规则涂白或删减。
3. **统计与成本**
   - 记录每次解析的开始/结束时间、总耗时（`duration_ms`）；
   - 统计外部调用次数：`api_calls`（提交+轮询或 LLM 调用总次数）、`llm_calls`、`other_calls`；
   - 统计 Token（`prompt_tokens`/`completion_tokens`/`total_tokens`）与人民币预估成本 `cost_cny`，并保存每次外部调用的明细 `usage`。
4. **结果展示**
   - 解析历史表（耗时、API/LLM 调用、Token、成本）；
   - 按题目显示裁剪图、文本、片段数；
   - 原页定位框叠加：选中题目高亮红框，可勾选显示本页全部题目框（蓝框）。

## 成本口径

| 资源 | 单价口径 | 说明 |
|---|---|---|
| 腾讯云异步试卷切题 | ¥0.24/页（后付费刊例价） | 按实际提交页数统计；首次开通可能有共享免费资源包，实际现金支出可能为 0，账单以腾讯云为准 |
| `qwen3.5-ocr` | 输入 ¥0.5/百万 token，输出 ¥2/百万 token | 工作流估算口径，从响应 usage 统计 |
| `deepseek-flash` | 高峰：缓存命中 ¥0.04/M、未命中 ¥2/M、输出 ¥8/M；空闲时段 5 折：¥0.02/M、¥1/M、¥4/M | 人民币官方价；高峰为北京时间周一至周五 9:00–12:00、14:00–18:00（不含法定节假日），其余时段为空闲时段 |

## 主要接口

- `GET /api/health`、`GET /api/strategies`
- `GET /api/collections`、`POST /api/collections`（`{"name","description"}` 新建任务集合）
- `GET /api/collections/{id}`、`DELETE /api/collections/{id}`（删除集合及其全部任务、上传文件、解析产物）
- `GET /api/tasks?collection_id={id}`（按集合过滤任务）、`POST /api/tasks`（multipart：`name`、`description`、`collection_id`、`files` 多个）
- `POST /api/tasks/batch`（multipart：`collection_id`、`files` 多个 PDF）
- `GET /api/tasks/{id}`、`DELETE /api/tasks/{id}`
- `PUT /api/tasks/{id}/files/order`（`{"file_ids": [...]}` 调整文件顺序）
- `POST /api/tasks/{id}/runs`（`{"strategy": "tencent_async" | "workflow_7bad" | "agent_vision", "config": {...}}`，同步返回解析结果）
- `GET /api/tasks/{id}/runs`、`GET /api/runs/{run_id}`
- `/media/...`：预览页、裁剪图与原文件静态访问

## 目录结构

```
service/
├── app/
│   ├── main.py          # FastAPI 路由与静态页面
│   ├── db.py            # SQLite schema 与连接
│   ├── config.py        # 路径、策略、价格口径、环境变量读取
│   ├── files.py         # 上传、PDF/图片渲染、页序、裁剪图
│   ├── runner.py        # 运行编排、统计汇总、结果入库
│   ├── strategies/
│   │   ├── common.py    # StrategyResult / 成本计算
│   │   ├── tencent.py   # 腾讯云异步试卷切题
│   │   ├── workflow.py  # A1-64 工作流封装
│   │   └── agent.py     # Agent 视觉提取（墨迹带辅助 + deepseek-flash）
│   └── static/          # 前端 index.html / app.js / style.css
├── requirements.txt
└── README.md
```