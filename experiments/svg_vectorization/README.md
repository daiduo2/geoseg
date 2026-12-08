# GeoSeg 位图矢量化对照

ph01 当前使用[降噪后矢量化的八图基线](../multiscene_boundary/README.md)。早期直接从原 JPG 追踪的补分见 [多场景实验中的 ph01 矢量化补分](../multiscene_boundary/README.md#ph01-矢量化补分)。先追踪 SVG，再把原图支持的浅紫面回填到旧分区。

## Fig. 5A · 去字降噪后再矢量化

本轮主输入采用既有的 [`shared_input.png`](../local_boundary_evidence/preprocessed_input/shared_input.png)。它先填掉九处密度标注，再用横向中值滤波和轻度模糊减弱底纹，坐标和图幅保持原样。额外用 [仅填充文字的中间图](../local_boundary_evidence/preprocessed_input/local_constant_fill.png) 区分去字和后续滤波的影响。三组共用 VTracer 参数、目视归并和最近材料补填规则，并以同一份 [v6 曲线重整交付](../junction_lens_20261119_v2/delivery_v6_final/report.html) 为评价参考。

| 矢量化输入 | SVG 路径 | 超过一半面积落在原文字框内的面 | 与 v6 像素一致率 | 薄透镜 IoU |
| --- | ---: | ---: | ---: | ---: |
| 原图 | 180 | 66 | 98.56% | 0.905 |
| 仅去字 | 107 | 1 | 98.51% | 0.897 |
| 去字加降噪 | 64 | 2 | 98.85% | 0.906 |

降噪版只需归并 18 个有明确材料归属的面，原图组是 36 个。三组都保留 14 对材料邻接和各材料连通分量数。原先密度数字附近的凹口在降噪结果中消失，但薄透镜左尖相对 v6 向右缩了 11 px。右侧薄褐层也提前收尖，使透镜顶边直接接触橙色层的范围从 v6 的 5 列变成 26 列。这个局部偏差会把两条相关界面的同材料对距离 P95 拉高，单看整图一致率会漏掉。

- [三组 SVG 与差异对照](runs/vector_first_denoised_01/input_comparison.png)
- [降噪版原尺寸评估的放大叠图](runs/vector_first_denoised_01/comparison_v6.png) · [逐界面指标](runs/vector_first_denoised_01/comparison_v6.json) · [归并记录](fig5a_denoised_face_review.json)
- [仅去字组对照图](runs/vector_first_text_fill_01/comparison_v6.png) · [逐界面指标](runs/vector_first_text_fill_01/comparison_v6.json) · [归并记录](fig5a_text_fill_face_review.json)

沿用下节的两条复跑命令。去字降噪组在 `trace` 命令加 `--source denoised`，第二条命令使用 `fig5a_denoised_face_review.json`。仅去字组对应 `--source text_fill` 和 `fig5a_text_fill_face_review.json`。

## Fig. 5A · 先矢量化，再分区

本轮基线使用已验收的 [v6 曲线重整交付](../junction_lens_20261119_v2/delivery_v6_final/report.html)。原图与 v6 当时使用的裁图 SHA-256 相同，所有对照都在同一个 453 × 150 像素网格上。v6 的 `labels.npz` 用于像素和拓扑对照，`curves.npz` 的 15 条内部共享界面用于叠图和逐界面几何对照。

1. 对原始裁图运行 VTracer 1.0 的 `cutout + spline`，得到 180 个 SVG 路径。逐面重新着色，生成编号审阅图。
2. 对着原图和编号图，由 agent 将 36 个有明确材料归属的 SVG 面分到 8 种材料。黑描边、文字和混色等未分配像素用最近的已确认材料填充，涉及 9,132 像素（13.44%）。补填可能切开未分配的 SVG 面。分区生成步骤没有读取 v6 的曲线、标签或调色板。
3. 候选标签固定后再与 v6 对照。对每条 v6 界面按弧长均匀取样，到候选分区中相同材料对的像素边中点计算距离。该数值包含候选栅格化误差。

| 指标 | 相对 v6 的结果 |
| --- | --- |
| 像素一致率 | 98.56%（981 / 67,950 像素不同） |
| 连通分量数和材料邻接 | 8 种材料各自的四连通分量数相同，14 对材料邻接都保留 |
| 底部薄透镜（标签 8，ρ = 3.5） | 保持连通，面积从 v6 的 1,476 px 变成 1,384 px（约少 6.2%），IoU 0.905。原图数字附近形成凹口 |
| 逐界面偏差 | 薄透镜顶边 5/8 的距离 P95 为 4.78 px，5/6 斜边为 3.25 px |

目视上，左侧蓝层下界与 v6 接近，右上角薄帽的边缘受标注影响，底部透镜的上缘和右尖端需要复核。这个结果支持用 SVG 面建立分区初稿，薄层及短接点仍需要局部重整。人工修线耗时和独立原稿矢量精度尚未测量。独立复跑的 9 个文件和首跑逐一相同。

- [编号审阅图](runs/vector_first_01/face_review.png) · [归并记录](fig5a_face_review.json)
- [和 v6 的对照图](runs/vector_first_01/comparison_v6.png) · [含逐界面数据的指标](runs/vector_first_01/comparison_v6.json) · [候选标签](runs/vector_first_01/labels.npz)

在仓库根目录复跑。新运行用新的 `--run-id`，两条命令使用同一个 ID：

```powershell
uv run --locked --isolated --with vtracer==1.0.0 --with resvg-py==0.5.0 python experiments/svg_vectorization/run_vector_first.py trace --run-id vector_first_02
uv run --locked --isolated --with vtracer==1.0.0 --with resvg-py==0.5.0 python experiments/svg_vectorization/run_vector_first.py segment --run-id vector_first_02 --decisions experiments/svg_vectorization/fig5a_face_review.json
```

## 首轮摸底方案

### 要回答的问题

1. 直接从地质裁图追踪，能否找对地层边界，同时避开密度标注和边框？
2. 从已有分区追踪，能否减少路径节点，同时保住薄层、连通域和地层邻接？
3. 在同一段界面上，能否拖动一次控制点就更新两侧地层，并生成能继续供 GeoSeg 导出的 labels？

### 样本

| 样本 | 用途 |
| --- | --- |
| `synthetic_layers` | 干净平涂对照。脚本生成带倾斜界面、三材料交汇和薄透镜的剖面，每个像素的标签已知。 |
| `paper22_fig5a` | 发表图，带密度标注、纹理和楔形分区。使用 [已有裁图和审阅 labels](../../validation/curated/README.md#panel-provenance)。[原论文](https://doi.org/10.1016/j.epsl.2020.116700) 中的矢量几何用于后续独立核验，首轮以审阅 labels 为像素对照。 |

### 对照方案

| 路径 | 用途 |
| --- | --- |
| GeoSeg labels → `curve_editor` | 对照已有界面和控制点。直接画出曲线来比较几何。 |
| 原始裁图 → VTracer `cutout` + `spline` | 看直接追踪会保留哪些边界或描出哪些标注。保留原图色系。 |
| labels → VTracer `cutout` + `pixel` | 每个 label 分配唯一颜色，验证 SVG → labels 往返能否逐像素还原。 |
| labels → VTracer `cutout` + `spline` | 同样的标签调色板，用 1 px 简化容差测试节点减少与几何变化。 |
| 原始裁图 → Unlimited-SVG | 后续用同一裁图比较模型重绘的边界、薄层和标注。使用官方低温推理设置，记录模型版本与输入坐标变换。 |

首轮记录像素一致率、各标签 IoU、四连通分量、材料邻接、双向边界距离及 SVG 路径命令数，并读图检查薄层和交汇。直接追踪分组没有稳定的地层 ID，先评审图面并记录路径数量，待人工建立对应再算材料级指标。SVG 路径命令数和 GeoSeg 控制点数仅用于描述复杂度。

往返保真和手动可编辑性分开验证。拖点阶段用同一张目标叠图分别操作原生 GeoSeg 曲线和 VTracer 候选曲线。先把合成剖面的斜界面中段沿水平方向移动 5 px，保持三材料交点和底部端点。再调整 Fig. 5A 下部的薄楔尖端，以配准后的论文矢量为几何对照。记录拖点及补点次数、耗时、两侧更新情况、重栅格化后的连通性和邻接，并用带断层的独立样本复核。

### 首轮结果

完整输出见 [baseline_01](runs/baseline_01/metrics.json)，目视记录见 [review_baseline_01.json](review_baseline_01.json)。独立复跑的 13 个文件与首跑 SHA-256 逐一相同。

| 样本 | 原图直追 | labels → pixel | labels → spline（1 px） |
| --- | --- | --- | --- |
| [合成剖面](runs/baseline_01/synthetic_layers/comparison.png) | 4 条 SVG 路径，三材料交汇和薄透镜都可见 | 100% 像素一致 | 99.71% 像素一致，透镜仍连通，面积从 639 增到 754 px（约 18%） |
| [Fig. 5A](runs/baseline_01/paper22_fig5a/comparison.png) | 180 条 SVG 路径，密度数字、边框和底纹也被描出 | 100% 像素一致 | 99.26% 像素一致，9 条路径，底部薄楔仍连通，IoU 0.954 |

两张图在两种 labels 往返模式下都保住了参考分区的四连通分量数和正标签邻接。转换时 `cutout` 共享两侧边界几何，导出的 SVG 仍把各填充区写成独立路径。若要拖一次让两层一起更新，需要把边界接入 GeoSeg 的界面模型并做拖点对照。首轮没有测人工操作成本或实际断层图，也没有用论文矢量核验 Fig. 5A。Unlimited-SVG 的官方本地示例要求 Linux 和 NVIDIA GPU，本机为 Windows 和 AMD，留待有匹配环境时跑同样两张图。

### 首轮复跑

在仓库根目录运行。依赖进入 uv 隔离环境，生成物集中在本目录的 `runs/`：

```powershell
uv run --locked --isolated --with vtracer==1.0.0 --with resvg-py==0.5.0 python experiments/svg_vectorization/run_baseline.py --run-id baseline_01
```

每次使用新 `--run-id`，保留历史结果。每轮包含 `metrics.json`，每张图一个子目录，保存并排叠图、SVG 和往返后的标签。
