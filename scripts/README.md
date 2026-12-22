# scripts · 脚本索引

> 总入口见 [`../README.md`](../README.md)。每轮脚本独立目录，历史脚本不修改；新实验从 `A1-09/` 起。

## 环境

- Python：`C:/workspace/interview/____offerGiveMe/interview/a1_ocr/.venv/Scripts/python.exe`
- 依赖：`rapidocr_onnxruntime`（CPU，2/1 线程）、`onnxruntime 1.20.1`、`opencv-python`、`numpy`、`Pillow`、`pyarrow`
- 运行方式：`cd` 到对应 `scripts/<ID>/` 后执行 `python <脚本>`；各脚本用 `Path(__file__).resolve().parent` 定位项目与数据目录。

## 各目录

| 目录 | 算法/入口 | 说明 |
|---|---|---|
| `A1-02/` | `frozen/split_images.py`（v3）；`run_a1_02.py`、`evaluate_a1_02.py`、`build_report_a1_02.py` | v3 基线运行、评估、报告；`tencent_ocr_probe/probe.py` 为腾讯云 OCR 探测脚本（无凭据未实调） |
| `A1-03/` | `split_images_v4.py`；`run_a1_03.py`、`evaluate_a1_03.py`、`build_report_a1_03.py` | v4 修复 dev 五类问题 |
| `A1-04/` | `frozen/split_images_v4.py`；`run_a1_04.py`、`evaluate_a1_04.py`、`build_report_a1_04.py` | 冻结 v4 首次测试 clean_math_v1/test |
| `A1-05/` | `split_images_v5.py`；`run_a1_05.py --split dev|test`、`evaluate_a1_05.py`、`build_report_a1_05.py` | v5 六项增强（跨栏连续性、局部 OCR、竖线过滤、连通域保护、多区域、异常检测） |
| `A1-06/` | `split_images_v6.py`；`run_a1_06.py --split dev|test`、`evaluate_a1_06.py`、`build_report_a1_06.py` | v6 重叠边界多区域修复；**当前冻结算法 v6 在此** |
| `A1-07/` | `build_dataset.py`、`build_preview.py` | 构建 electronic_v2 数据集与预览页 |
| `A1-08/` | `frozen/split_images_v6.py`、`split_images_v6.py`；`run_a1_08.py --tag cold`、`evaluate_a1_08.py --tag cold` | 冻结 v6 首测 electronic_v2；只读原图；报告页见 `../results/A1-08/` |
| `A1-09/` | `run_a1_09.py`、`frozen/run_a1_09.py`、`evaluate_a1_09.py`、`build_report_a1_09.py`、`prompt.txt`、`schema.json` | 纯 VLM 基线（deepseek-flash）3 Task 首测 |
| `A1-10/` | `run_a1_10.py`（v1/v2）、`run_a1_10_think.py` / `run_a1_10_think16k.py`（v4/v5）、`run_zoom_refine.py`（v3）、`evaluate_a1_10.py`、`build_report_a1_10.py` | 验证集针对性优化：归一化/像素提示、局部放大细化、思考模式；`prompts/`、`schemas/`、`frozen/` |
| `A1-11/` | `build_candidates.py`（OCR+残差候选块/标注页）、`run_grouping_a1_11.py`（VLM 分组，不输出坐标）、`evaluate_a1_11.py`、`build_report_a1_11.py` | 混合架构验证：候选块（T1 32 / T2 82 / T3 91）+ VLM `block_ids` 分组 + 程序 bbox/fragment |
| `bad_case_library/` | `build_library.py` | 生成统一 Bad Case 类型库（`data/bad_cases/library.json`、`results/bad_cases/README.md`） |

## 各脚本职责（每轮一致）

- **`split_images_vN.py`**：算法本体。读原始图片路径列表 → 返回 `(questions, anomalies)`；不依赖标注。核心步骤：`layout`（二值化分栏）→ `ocr`（带缓存）→ `anchors`（编号槽锚点/补号）→ `boundary`（空白带边界/连通域保护）→ `split_with_anomalies`（划区间、多区域 fragment、`_resolve_overlaps`）。
- **`run_a1_0x.py`**：冻结配置、逐 Task 推理、渲染裁图、写 `predictions.json` / `timing.json` / `freeze.json`。推理阶段**不得读参考标注**。
- **`evaluate_a1_0x.py`**：评估阶段才读参考标注；按「题号 + 同号出现序」配对，比较片数/页序/墨迹（`INK_PX_TOL=30`、`IOU_INFO=0.8`），输出 `reference.json`、`comparison.json`、`bad_cases.json`。
- **`build_report_a1_0x.py`**：生成自包含 `results/A1-0x/index.html`。
- **`frozen/`**：冻结副本，测试期间不可改；哈希写入各轮 `freeze*.json` 与 `results/A1-0x/sha256.json`。

## 当前推荐运行方式

```bash
PY="C:/workspace/interview/____offerGiveMe/interview/a1_ocr/.venv/Scripts/python.exe"
BASE="C:/workspace/interview/____offerGiveMe/project/jsxst/scripts"

# V1 回归（A1-06 v6）
cd "$BASE/A1-06"
"$PY" run_a1_06.py --split dev && "$PY" evaluate_a1_06.py --split dev

# electronic_v2（已有首测结果，重跑会命中或补 OCR 缓存）
cd "$BASE/A1-08"
"$PY" run_a1_08.py --tag cold && "$PY" evaluate_a1_08.py --tag cold

# 重建 Bad Case 类型库
cd "$BASE/bad_case_library"
"$PY" build_library.py
```
