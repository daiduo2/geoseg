# GeoSeg 实验索引

| 目录 | 内容 |
| --- | --- |
| [图 6b 右肩长带与碎片合回](multiscene_boundary/README.md#uge6b-merge) | 逐个追踪 83 个新小块。框内合回 4 个，核对双峰、下倾长带和框外冻结。 |
| [独立论文的连续剖面复核](multiscene_boundary/README.md#uge6b) | Uge 等图 6b。沿用同一工作台，核对原图 Vp 色标、右侧过渡带、浅部碎片及框外冻结。 |
| [组会 MVP：八图边界复核](multiscene_boundary/README.md#meeting-mvp) | 统一拟合、共享接点、色标分档、人工补点复算与材料面导出。含可直接打开的离线演示及更新后的组会 PPT。 |
| [multiscene_boundary](multiscene_boundary/README.md) | 八图降噪基线对照，含 Fig. 5A v6、ph01 降噪后矢量化、逐图来源和人工补点。 |
| [边界修正三组对照](multiscene_boundary/README.md#routing-trial) | 固定重定位、独立审阅选法、自主视觉选法。整图留出并逐窗比较修后盲审、像素误差和薄尖截面。 |
| [三候选修后盲选](multiscene_boundary/README.md#postselect-trial) | 将原边、去尖刺和重定位的结果匿名并列，对照 Fig. 5A 的假尖刺与真实薄尖，复核历史尖端判别证据。 |
| [ph01 独立图源检验](multiscene_boundary/README.md#ph01-transfer) | 在另一篇论文的同图中配对原有橄榄色尖端与注入伪刺，沿用三候选与换序盲选，并复核尖部厚度和五列偏移。 |
| [ph01 与 Fig. 5A 局部重定位](multiscene_boundary/README.md#local-relocation) | 冻结伪刺两侧边段，对照原边与整窗重定位。四窗换序盲选，量测伪刺残差、邻边改动和真尖末端。 |
| [ph01 整图盲查与实际补点](multiscene_boundary/README.md#ph01-full-replay) | 先独立读降噪整图，再与历史标记核对。三处折返共补六点，含整图前后对照、剩余疑点和分阶段计时。 |
| [ph01 整图尖角保形复核](multiscene_boundary/README.md#ph01-corner-pass) | 从修前残差横扫全图，锁定 W4 双折和棕舌两端，分段平滑。含整图、同色标残差、逐窗取舍与几何验证。 |
| [ph01 棕带碎面、橄榄夹面与早期版本追溯](multiscene_boundary/README.md#ph01-face-repair) | 以上轮保形曲线为基线，核对 SVG 面与材料归属。含早期同窗对照、修前修后整图、固定色标残差和可编辑材料 SVG。 |
| [色带连通、夹层底图支持与碎片合并验收](multiscene_boundary/README.md#ph01-acceptance) | 用 ph01 锁角版、面归属修后及局部合并候选回放断带、重边和真薄层。核对下部偏右两片的来源，对照现有邻接合并与按底图分还两侧。 |
| [svg_vectorization](svg_vectorization/README.md) | 位图到 SVG 的对照实验。比较原图追踪、分区追踪和现有曲线编辑器。 |
| [layer2](layer2/README.md) | 分区边界的曲线拟合、平滑与交汇对照。 |
| [3d_schematic](3d_schematic/docs/experiment_plan_repair/README.md) | 三维示意图的文字去除与修复。 |
| [synthetic_benchmark](synthetic_benchmark/) | 合成算例。 |
| [anchor_confidence_20261119_sop](anchor_confidence_20261119_sop/) | 界面端点、区域邻接与交汇的证据实验。 |
| [local_boundary_evidence](local_boundary_evidence/) | 局部界面证据。 |
| [full_boundary_20261119_v1](full_boundary_20261119_v1/) · [回放](full_boundary_replay_20261119_check1/) | 全图边界修正实验。 |
| [junction_lens_20261119_v2](junction_lens_20261119_v2/) · [回放](junction_lens_replay_20261119_check1/) | 交汇与透镜体修线实验。 |
| [archive](archive/README.md) | 已归档的历史实验。 |

实验入口和复跑命令放在各目录索引。大型生成物留在各实验的输出目录。用于对照的已有样本从 [validation](../validation/README.md) 引用。
