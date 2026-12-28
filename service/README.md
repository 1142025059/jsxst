# service · 试卷切题工作台（异步 API + 队列 + Worker + 静态前端）

> 总入口见 [`../README.md`](../README.md)。本目录提供一个可直接运行的轻量前端/后端服务：上传试卷任务、按顺序管理多文件、选择策略解析题目、查看定位框与裁剪图，并统计每次解析的耗时、外部调用次数与预估成本。

## 快捷启动（桌面一键打开）

项目根目录提供启动方式：

- `launch.vbs`：后台静默执行 `dev.bat start`，等待 `http://127.0.0.1:8001/api/health` 就绪后，用默认浏览器打开页面。
- `dev.ps1 start|stop|status|restart`：管理本项目的 **API 进程**（uvicorn，`--port 8001`）和 **Worker 进程**（`python -m app.worker`），不会影响 notebook 的 8000 服务；日志在 `service/data/uvicorn*.log` / `worker*.log`。
- `dev.bat`：双击/命令行入口，转发到 `dev.ps1`。
- 桌面快捷方式：目标为 `wscript.exe "<项目根>\launch.vbs"`，图标使用 `service/app/static/favicon.ico`。

## 快速启动

本地最省事的方式：

```powershell
.\dev.ps1 start
```

也可以分开启动两个进程：

```powershell
# 终端 1：API
.\.venv\Scripts\python.exe -m uvicorn app.main:app `
  --app-dir service --host 127.0.0.1 --port 8001

# 终端 2：Worker（在 service 目录下）
cd service
..\.venv\Scripts\python.exe -m app.worker
```

打开 <http://127.0.0.1:8001>。

- 依赖见 [`requirements.txt`](requirements.txt)。
- 首次启动自动创建 `service/data/jsxst.db`、`service/data/uploads/`、`service/data/runs/`；这些运行时数据已被 `.gitignore` 忽略，不会提交。
- 支持环境变量覆盖：`JSXST_DATA_DIR`、`JSXST_DB_PATH`，以及下文的 profile/backend/worker 配置。

## 服务端架构与部署

```text
浏览器
  ↓
FastAPI 异步 API（无状态；POST /runs 返回 202 + run_id）
  ├─ TaskRepository 接口 → 本地 SQLite / 未来 PostgreSQL
  ├─ BlobStorage 接口    → 本地 service/data / 未来 OSS/S3
  ├─ JobQueue 接口       → 本地 parsing_runs(status=queued) / 未来 Redis/Celery/Arq
  └─ RateLimiter 接口    → 仅预留架构位置，当前不启用
                    ↓
Worker 进程（python -m app.worker，asyncio 调度 + 分策略隔离线程池）
  ├─ 原子认领 queued run，写 running / heartbeat（事件循环异步维护）
  ├─ 工作流/通用通道：单进程默认最多并发执行 10 个 run（JSXST_WORKER_CONCURRENCY）
  ├─ 腾讯云异步切题通道：强制串行 1 个在途任务（数据库级全局单任务约束），不占用工作流并发槽位
  ├─ 执行 tencent_async / workflow_7bad（同步策略管线 offload 到各自线程池）
  └─ 写回 success/failed、题目结果和裁图
```

- **API 不在请求线程内执行解析**：`POST /api/tasks/{id}/runs` 只入队并返回 `202`，前端轮询 `GET /api/runs/{run_id}` 或 `/api/runs/batch?ids=...`。
- **Worker 是异步并发的独立进程**：一个 Worker 进程用 asyncio 事件循环认领任务、维护心跳，并把同步策略管线放进分策略隔离的线程池执行。**工作流保持原有并发度（默认 10）**；**腾讯云异步切题强制串行（始终最多 1 个 submit+poll 生命周期在跑）**，其余腾讯云任务保持在队列中等待，不会被提前认领，也不会阻塞或占用工作流并发槽位；多个 Worker 进程存在时，数据库认领约束仍保证全局最多一个腾讯云 run 处于 running。需要进程级隔离/CPU 扩展时，仍可水平增加多个 Worker 实例。
- **可替换的本地/生产适配器**：本地默认 `profile=local`、`db=sqlite`、`queue=sqlite`、`blob=local`，不需要任何中间件；未来部署只需替换对应实现并设置环境变量。
- **故障恢复**：Worker 定期写 `heartbeat_at`，服务启动/轮询时回收超时租约（超过 `JSXST_WORKER_STALE_SECONDS`），按 `JSXST_WORKER_MAX_ATTEMPTS` 重试或失败。
- **限流**：当前未实现；线上部署前的推荐位置是队列并发度、策略供应商配额和租户配额，不阻塞当前 API 主流程。

可用环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `JSXST_PROFILE` | `local` | 运行环境标识：`local` / 未来 `production` |
| `JSXST_DB_BACKEND` | `sqlite` | 数据库适配器：本地 `sqlite`，未来 PostgreSQL |
| `JSXST_QUEUE_BACKEND` | `sqlite` | 队列适配器：本地 `sqlite`（DB 队列），未来 Redis/Celery/Arq |
| `JSXST_BLOB_BACKEND` | `local` | 对象存储适配器：本地 `local`，未来 OSS/COS/S3 |
| `JSXST_WORKER_POLL_SECONDS` | `1.0` | Worker 空闲轮询间隔 |
| `JSXST_WORKER_HEARTBEAT_SECONDS` | `10.0` | Worker 心跳间隔 |
| `JSXST_WORKER_STALE_SECONDS` | `900.0` | 超时租约回收阈值 |
| `JSXST_WORKER_MAX_ATTEMPTS` | `3` | 同一 run 最大尝试次数 |
| `JSXST_WORKER_CONCURRENCY` | `10` | 单个 Worker 进程内工作流/通用 run 的并发数上限（1–64）；腾讯云切题固定单独串行，不受此变量影响 |
| `JSXST_WORKER_ID` | 主机名-PID | 可选固定 Worker 标识 |

## 必需的 API 凭据（仅通过环境变量提供，不写入仓库/日志/数据库）

| 策略 | 环境变量 |
|---|---|
| 腾讯云异步试卷切题 | `TENCENTCLOUD_SECRET_ID`、`TENCENTCLOUD_SECRET_KEY`（可选 `TENCENTCLOUD_REGION`，默认 `ap-guangzhou`） |
| 阿里云百炼试卷切题 | `ALIBABA_CLOUD_ACCESS_KEY_ID`、`ALIBABA_CLOUD_ACCESS_KEY_SECRET`（RAM 授权 `edututor:CutQuestions`）、`BAILIAN_WORKSPACE_ID`；图片公网托管二选一：`ALIYUN_OSS_BUCKET`（可选 `ALIYUN_OSS_ENDPOINT` 默认 `https://oss-cn-hangzhou.aliyuncs.com`、`ALIYUN_OSS_PREFIX` 默认 `jsxst/aliyun_cut/`、`ALIYUN_OSS_ACCESS_KEY_ID`/`ALIYUN_OSS_ACCESS_KEY_SECRET` 默认复用上面的 AK/SK）或 `JSXST_PUBLIC_BASE_URL`（公网可访问的本服务地址，如 `https://xxx.example.com`，映射 `{base}/media/<preview_path>`） |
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
     - **轻量结果整理规则**：同一个 `ResultList` 中的多个 `Coord` 按其 `CoordPageIndex` 合并为同一道题的多个片段（覆盖跨栏/跨页）；如果 `Question[].ResultList` 外层条目自身没有文本/选项/图示/表格（空壳容器），自动展开为内层子题，并把错挂的子题图示按「文字提及图示 + 纵向重叠」重新归属到对应子题，同时复用外层容器左边界补回嵌套子题缺失的题号边距；如果父题本身有题干，则把内层子题的文本合并回父题，不拆分复合题；重叠且文本包含的重复条目（如嵌套里的局部残行与后续完整题）合并到较完整条目；如果某个 `ResultList` 条目只识别出选项（如单独的 `D. ...`），按坐标重叠/下方相邻规则合并到所属题，避免多出一条假题；题号按切题结果顺序 1..N 重新编号，不使用 OCR 识别出的表面题号；不做扩框、空白涂白、孤儿合并等额外后处理。
     - 提交接口不自动重试，避免重复计费；同一 `JobId` 轮询查询不计费；最终 `Describe` 响应保存到 run 目录的 `tencent_raw_response.json`。
     - **强制串行**：独立于工作流并发的单独通道，最多同时运行 1 个腾讯云异步任务（含进程内锁 + 队列数据库级全局约束）；其余腾讯云任务排队等待，不占用工作流槽位。
   - `aliyun_cut`：阿里云百炼 EduTutor `CutQuestions`（同步单页接口，公测免费 1000 次/天、5 QPS）。
     - `image` 只接受公网图片 URL：每页预览 JPEG 先上传 `ALIYUN_OSS_BUCKET` 生成 600s 临时签名 URL（调用结束即删对象）；未配置 OSS 时可用 `JSXST_PUBLIC_BASE_URL` 走本服务 `/media/<preview_path>`；
     - 每页调用 1 次 `/service/cutApi`（`workspaceId` 走 query，body `image` + `parameters: {struct: true, extract_images: false}`），`data` 是 JSON 字符串需二次解析；
     - **轻量结果整理规则**：每题 `pos_list` 的每个 8 元组四边形（4 个点）转轴对齐 bbox 并各生成一个片段（同题多框保留为多片段）；坐标系自动识别原图像素 / 归一化（可用 `ALIYUN_CUT_COORD_SPACE=pixel|norm1000|norm1` 强制）；`info` 的题干 + 选项 + 子题拼为题目 text，答案单列为 `answer_text`，题型记为 `question_type`；题号按返回顺序 1..N 重新编号；不做扩框、空白涂白等后处理；
     - 原始响应保存到 run 目录 `aliyun_cut/page_XXX_response.json`；公测免费，成本按 0 元统计（`usage.detail` 记录每页 request_id / 耗时 / input_tokens / output_tokens）；
     - 走通用 Worker 并发池（非腾讯云串行通道），模块内用全局节流保证不超过 5 QPS。
   - `workflow_7bad`：A1-67 + A1-68 切题工作流（同步策略管线，由异步 Worker 调度并发执行）。
     - `qwen3.5-ocr` 全页行级 OCR → 不分栏候选块与伪图示过滤 → `deepseek-flash` thinking 语义分组（候选表不含栏号）→ 空间聚类片段 + 规则扩框 + `deepseek-flash` 全块 VLM 清洗 → 全局重复墨迹校验与擦除（A1-68，保守保护，无参考标注）；
     - 提示词与确定性规则均为通用策略，不针对单卷硬编码：分组/清洗提示词位于 `service/app/strategies/prompts/`；分组后会把与唯一题行同行紧邻的 ignored 细小公式残片（括号/分数/根式碎片）召回；清洗前给出同行紧邻公式残片几何提示，清洗后保护与保留文字同行的细公式残片、当前题首个题号/题干锚点，并阻止删空全部可见正文；
     - 每次运行使用独立工作目录 `service/data/runs/run_<id>/workflow`，不会覆盖历史结果；重复墨迹清理后的裁图写入 `clean/crops/predicted_dup/`，并保留 `clean/crops/predicted/` 原图与 `clean/dup_check/decisions.json`。
   - `workflow2`：切题工作流2（直接 OCR + 规则后处理，无 DeepSeek 分组/清洗）。
     - 每页调用 `qwen3.5-ocr` 两次：原始题目框识别 prompt（`workflow2_question_regions.txt`）+ 行定位 prompt（`workflow2_line_localization.txt`）；
     - 规则主路径为「行定位题号锚点 + 页面墨迹包围盒」（`INK_THRESHOLD=170`）：屏蔽“一、选择题/二、填空题/三、解答题”等大题标题（支持跨行续行）和页脚页码（纯数字或“第X页 / 共Y页”等页脚文字，且位于页面底部区域）；若首个大题标题前存在“注意事项/考生须知/考试说明/答题须知”说明块，则整块忽略（其中的 `1./2./3.` 编号不作为题号）；若仍有位于首个大题标题前且题号与下方重复的锚点，也回退判定为说明编号并忽略；按题号锚点分栏并用栏间空白确定栏界；相邻题按“从下一题锚点上方向上扫描到的第一段空白行间隙中点”拆分（不按最大空白切，避免切进表格/公式），并把下一题公式/大括号上沿墨迹归入下一题；每栏第一题锚点前的残余墨迹按阅读顺序归上一题（跨栏/跨页续片）；一个题号跨栏时输出多个 fragment；
     - 无题号锚点的页面回退到 A1-75 原始题框规则（裁大题标题、按题号锚点拆分合并框、按阅读顺序归并）；
     - 运行产物写入 `service/data/runs/run_<id>/workflow2/`（`qwen_regions/`、`qwen_lines/`、`predictions.json`）；runner 生成的交付裁图为无损 PNG（`crops/q_XXX.png`），用于严格评测时与预览页墨迹逐像素对齐。
3. **异步运行**
   - `POST /api/tasks/{id}/runs` 创建 `queued` 状态的 `parsing_runs` 记录并立即返回 `202`；
   - Worker 原子认领后写 `running`，执行策略后写 `success/failed`，前端轮询状态并展示结果；
   - 同一 Task 不同策略、不同 Task 都能独立排队；工作流默认并发 10 个 run，腾讯云切题独立通道强制串行 1 个 run；需要时也可多实例水平扩展（腾讯云全局仍只允许一个 running）。
3. **统计与成本**
   - 记录每次解析的开始/结束时间、总耗时（`duration_ms`）；
   - 统计外部调用次数：`api_calls`（提交+轮询或 LLM 调用总次数）、`llm_calls`、`other_calls`；
   - 统计 Token（`prompt_tokens`/`completion_tokens`/`total_tokens`）与人民币预估成本 `cost_cny`，并保存每次外部调用的明细 `usage`。
4. **结果展示**
   - 解析历史表（耗时、API/LLM 调用、Token、成本、排队/运行状态）；
   - 按题目显示裁剪图、文本、片段数；
   - 原页定位框叠加：选中题目高亮红框，可勾选显示本页全部题目框（蓝框）；
   - **标准标注**：`service/app/references/raw_task_references.json` 按 PDF SHA-256 保存 Task1–Task99 的标准标注（99 PDF / 277 页 / 2041 题），结果页点击「标准标注」可在原页上查看绿框（可左右翻页，左侧按题号列出逐题标注，点击定位并高亮该题）。
5. **一键评测**
   - 严格评测口径与 `scripts/A1-65/evaluate_examsplit.py` 一致：按题号+同号出现序配对，要求片段数/页序一致，并在预览页 `ink<170` 上比较，miss/extra 均为 0 才通过；**评测对象是最终交付裁图 `run_questions.crop_path`**（已做 VLM 涂白与重复墨迹清理），把裁图像素映射回原页坐标后再与标准标注比墨迹，不再使用 `fragments_json` 里的原始 bbox 中间态；
   - 单任务级：结果页点击「一键评测」评测当前显示的 run；任务集合级：任务集合页点击「一键评测」，评测集合内每个任务最新一次成功 run；
   - 默认只跑严格评测；勾选「同时开启 LLM 复核」后，仅对严格未通过题调用 `deepseek-flash`（`scripts/A1-64/prompt_judge_v2.txt` 口径，**2 图证据**），无 `DEEPSEEK_API_KEY` 时给出提示；**复核只发送图1参考裁图（与人类视图同字节）和图2交付预测裁图（直接复用交付裁图原始字节）**，不再向模型发送 overview/zoom 辅助图，保证 LLM 看到的图片与人类看到的完全一致；提示词明确图2边缘被截断到只剩笔画顶端/半截、无法直接辨认的字形碎片（如邻题题号残笔）按可接受噪点 pass，禁止按题号顺序或参考题号猜成具体邻题文字；
   - 评测在后台线程异步执行并持久化到 `run_evaluations` 表，前端轮询进度。接口：`GET /api/tasks/{id}/reference`、`POST /api/runs/{run_id}/evaluate`、`GET /api/evaluations/{id}`、`POST /api/collections/{id}/evaluate`、`GET /api/evaluation-batches/{batch_id}`。
   - **两阶段缓存复用**：同一 run 的严格评测结果会缓存；再次点击一键评测直接复用，不再重跑。勾选 LLM 复核时只在缓存的严格结果上追加复核阶段（`_run_llm_stage_job`），集合评测同样复用已有严格结果（`evaluation_batch_items` 记录批次引用）。
   - **逐题展开对比**：严格评测结果按题列出，点击任意题目展开左右并排裁剪图（左标准标注原始裁剪图、右最终交付裁图，均不加边框）；接口 `GET /api/runs/{run_id}/compare?question_no=&occurrence=&side=ref|pred`。
   - **人工复测（Human pass / Human fail）**：人工复测默认与 LLM 复测结果一致（未显式改判的题目自动跟随 LLM），严格未通过的题目（不含多出的预测题）支持人工逐题改判/恢复跟随 LLM，持久化到 `evaluation_human_reviews`，按 `reference_hash` 与当前标准标注绑定，标准标注修改失效时同步清理；最终口径按「人工终裁（默认继承 LLM）> 严格程序分」计算，评测汇总卡、Task 全通过、Bad Case 排序均使用最终口径。接口 `POST /api/evaluations/{eval_id}/human-reviews`（`{"order_idx": 0, "verdict": "pass|fail|null"}`）。

## 成本口径

| 资源 | 单价口径 | 说明 |
|---|---|---|
| 腾讯云异步试卷切题 | ¥0.24/页（后付费刊例价） | 按实际提交页数统计；首次开通可能有共享免费资源包，实际现金支出可能为 0，账单以腾讯云为准 |
| 阿里云百炼试卷切题 CutQuestions | ¥0（公测免费） | 单账号单接口 1000 次/天、5 QPS；每页 1 次调用；商用价格以阿里云官方为准 |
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
- `POST /api/tasks/{id}/runs`（`{"strategy": "tencent_async" | "workflow_7bad", "config": {...}}`，创建排队 run，返回 `202` 与 run 详情）
- `GET /api/tasks/{id}/runs`、`GET /api/runs/{run_id}`、`GET /api/runs/batch?ids=1,2,3`
- `/media/...`：预览页、裁剪图与原文件访问（通过 `BlobStorage` 接口）

## 目录结构

```
service/
├── app/
│   ├── main.py          # FastAPI 异步路由（薄 API 层）
│   ├── repository.py    # TaskRepository 接口 + SQLite 本地实现
│   ├── job_queue.py     # JobQueue 接口 + SQLite 队列本地实现
│   ├── blob_storage.py  # BlobStorage 接口 + 本地文件实现
│   ├── worker.py        # 独立后台 Worker（asyncio 调度 + 有界运行线程池）
│   ├── db.py            # SQLite schema 与连接
│   ├── config.py        # 路径、策略、profile、价格、环境变量读取
│   ├── files.py         # 上传、PDF/图片渲染、页序、裁剪图
│   ├── runner.py        # run 执行、统计汇总、结果入库
│   ├── strategies/
│   │   ├── common.py    # StrategyResult / 成本计算
│   │   ├── tencent.py   # 腾讯云异步试卷切题
│   │   ├── aliyun_cut.py # 阿里云百炼 CutQuestions（同步单页 + OSS 临时签名 URL）
│   │   ├── workflow.py  # A1-67 + A1-68 工作流封装
│   │   └── workflow_pipeline.py  # 不分栏候选/空间聚类清洗/全局重复墨迹校验
│   └── static/          # 前端 index.html / app.js / style.css
├── requirements.txt
└── README.md
```