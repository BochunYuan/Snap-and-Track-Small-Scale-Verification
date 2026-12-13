# Snap-and-Track 小规模验证实验

[查看实验结果和局限](RESULTS.md) · [四组对照图](figures/pilot_results.png) · [机器可读汇总](results/summary.json) · [本次运行记录](results/run.json)

这组实验检查从读图、识别字段、配对金额到商品分类和人工复核的六个问题。2026 年 12 月 12 日在本地运行。实验针对项目初期提出的方案，所有数字来自本次公开数据实验。未读取团队自采测试照片、测试标签或正式模型权重。

## 本机复现

从 GitHub 新下载本仓库时，请先按[安装与数据准备](README.md#reproduce-the-experiments)配置环境和下载公开输入。下方命令适用于已准备好数据、模型和相邻目录虚拟环境的原始本机布局。

在当前项目目录下执行以下命令。脚本优先使用已有的 `../snap-and-track/.venv/bin/python`，运行时不联网。

```bash
cd "Small-scale verification test"
./run.sh                    # 完整实验，包含 OCR 和两个模型的短时微调
./run.sh --quick            # 可选，仅运行字段基线、价格配对、分类基线和阈值分析
../snap-and-track/.venv/bin/python -B -m pytest -q tests
```

两种运行模式都会新建 `runs/<UTC时间>/`，不覆盖 [results/](results/) 中保留的完整实验。自动化测试检查实验方法和这份保留结果。重新生成图表可执行 `../snap-and-track/.venv/bin/python -B tools/plot_results.py`，默认读取保留结果。

## 六项实验与代码入口

| 研究问题 | 控制条件与改变的因素 | 代码和逐条证据 |
| --- | --- | --- |
| 1. 图像缩小会损失多少信息？ | 同一张公开小票的原图和宽高各减半版本，使用相同的 PaddleOCR v5 模型 | [OCR](ocr_check.py) · [区域对照](results/ocr_regions.csv) |
| 2. 布局信息有用吗？模型能学到字段吗？ | 固定训练、验证小票与标注词，比较纯文本和加坐标的逻辑回归，再独立微调 LayoutLMv3 | [线性模型](layout_check.py) · [LayoutLMv3](layoutlm_check.py) · [逐词结果](results/layoutlmv3_predictions.csv) |
| 3. 如果少读一个金额，其他商品会被配错吗？ | 在 CORD 里保留或移除价格框，比较按顺序和按几何位置配对 | [配对](pairing_check.py) · [每次遮挡](results/price_links.csv) |
| 4. 能否识别未见过的商品？ | 同一批数据上比较查表、TF-IDF、SBERT 和小规模微调的 DistilBERT，单独考察店名 | [基线](category_check.py) · [微调](distilbert_check.py) · [各次基线成绩](results/classification_scores.csv) |
| 5. 置信度能帮助减少复核吗？ | 固定分类器，在预设阈值上同时统计准确率、覆盖率和接受数量 | [基线阈值](results/review_thresholds.csv) · [微调阈值](results/distilbert_thresholds.csv) |
| 6. OCR 的错误会影响分类吗？ | 固定商品区域、分类器和店名，仅替换商品名输入，漏读计错 | [输入替换](distilbert_check.py) · [同一商品三种输入](results/ocr_to_category.csv) |

## 数据和复现边界

- 使用 [Snap-and-Track 主分支快照](https://github.com/zxx3312/Snap-and-Track/tree/b2a9aec3d0864a037e54c87fb5b749595dc08b4c) 中需要的源码和 v12 公开训练、验证文件。原样副本位于 `upstream/`，运行前校验 [Git 文件哈希](upstream.lock.json)。根目录下的 Python 文件是本次新增的实验代码。
- 类别使用仓库最终版 [N01–N12](https://github.com/zxx3312/Snap-and-Track/blob/b2a9aec3d0864a037e54c87fb5b749595dc08b4c/docs/label_scheme_v4.md)。[common.py](common.py) 调用原仓库的划分检查，核对训练与验证商品名、分组、来源和图片。WildReceipt 仅保留能在公开 `train.txt` 中找到的记录，再沿用 v12 的训练与验证归属。字段实验和分类实验的验证数据可以重叠，同一实验的训练与验证小票不重叠。
- WildReceipt 样本按 `SHA-256("441|" + 路径)` 排序后取前 120 张训练和 40 张验证，后者前 24 张用于 OCR。[样本清单](results/wildreceipt_sample.csv) 保留相对路径和图片哈希。分类抽样保留 [v12 训练行号](results/classification_draws.csv)，其索引和验证行索引都从 0 开始。
- 离线运行从相邻目录读取公开数据，并使用本机缓存的 MiniLM。若移动文件夹，可用 `WILD_ROOT` 指向含 `train.txt`、`class_list.txt`、`image_files/` 的目录，用 `CORD_VALIDATION` 指向 CORD v2 的 `cord-v2-validation.arrow`，用 `MINILM_DIR` 指向 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) 的本地模型目录。可用 `PYTHON_BIN` 指定其他 Python 可执行文件的绝对路径。
- [依赖版本](requirements.txt) 记录本机环境。本机实验使用了约 780 MB 的官方基础模型，权重可通过准备脚本下载，包括 [PaddleOCR 检测](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det)和[英文识别](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec)、[LayoutLMv3](https://huggingface.co/microsoft/layoutlmv3-base) 和 [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased)。模型版本和 SHA-256 分别见三个模型的 `*.lock.json`。本机 PaddleOCR 是 3.7.0，仓库锁定 3.3.2，使用相同的 v5 模型名称与仓库推理选项。实验不保存新微调权重。
- 本地副本保留上游出处。数据来源包括 [WildReceipt](https://mmocr.readthedocs.io/en/stable/user_guides/data_prepare/kie.html)、[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) 以及 v12 使用的 Open Food Facts 和 lxe 数据。具体来源与许可见 [v12 数据说明](https://github.com/zxx3312/Snap-and-Track/blob/b2a9aec3d0864a037e54c87fb5b749595dc08b4c/data/classification_v12/README.md)。
