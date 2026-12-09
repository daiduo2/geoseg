# 八图多场景边界对照

<a id="meeting-mvp"></a>

## 组会 MVP：从八张已识别剖面到可复核的材料边界

[打开离线演示](../../deliverables/geoseg_mvp_20261209/index.html) · [整包下载](../../deliverables/GeoSeg_MVP_八图离线演示.zip) · [组会 PPT v4.5](../../deliverables/GeoSeg_组会_v4.5_边界算法与多场景应用.pptx)

12 月 6 日组会反馈要求先用相对普适的基本算法展示多个已识别实例，比较分区粗细，在破碎处给人工补点留入口。本原型以八张已登记的降噪裁图及其初分区为输入，用同一套三次样条参数重新拟合共享边界。共 237 段内部界面，212 段完成拟合，20 段过短、5 段受约束而回退；124 个内部共享接点保持原位。八张裁图中有同一来源的不同面板。交付范围为像素坐标中的材料面与标签网格。

打开网页时先读残差，再切换降噪底图和共享边界。三张连续速度剖面支持 4、8、16、32 档对照。ph01 另列已审阅的锁角与修面结果，其他图保留各自的人工复核清单。每张图都可打开材料 SVG、标签与材料代表色数组、输入指纹和复核记录。八份 SVG 的像素中心回填均与所导出标签一致。将完整压缩包解压后打开 `index.html` 即可离线演示。

从仓库根目录运行 `uv run --locked python -B experiments/multiscene_boundary/mvp/run.py --out runs/mvp_new` 可复建到新目录。网页的“选控制点”会在开放内部界面上选格点、记录界面编号并下载 JSON。按页面生成的命令加 `--case` 和 `--edits` 可在另一输出目录局部重拟合和导出。已用浏览器在 W4 下载两个控制点并完成实际复算；这次操作走查与历史 W4 定量对照分别记录。跨过色带的碎面需要复核材料归属，遮挡处保留人工判断。项目默认分割算法沿用现有版本。

## 连续剖面的颜色信息复核（12 月 9 日）

<a id="uge6b-merge"></a>

### 图 6b 第二轮 · 锁住右肩后合并短碎面

在 [MVP 首页](../../deliverables/geoseg_mvp_20261209/index.html) 打开 Lord Howe Rise，切换第一轮和第二轮即可看两版整图。[纯色、实际边界与固定 0–48 残差](granularity/uge6b_merge/comparison.png) · [逐块去向](granularity/uge6b_merge/lineage.json) · [冻结核查](granularity/uge6b_merge/checks.json)。

从第一轮接受版的残差定位右肩，再按候选像素对照降噪图。面积小于 16 像素的四连通块由 106 增至 186，其中 103 个保持原足迹，3 个旧足迹被取代，新出现 83 个。右肩许多小块沿同一条斜向黄绿带依次排开；在整图尺度上可连贯辨认。[逐块底图对照 1](granularity/uge6b_merge/review_1.png) · [对照 2](granularity/uge6b_merge/review_2.png) · [对照 3](granularity/uge6b_merge/review_3.png)。每对小图左边是降噪图，右边的品红色标出该块。

保留上一轮选框 [445,68,710,123)，冻结 x ≥ 490 的峰顶和下倾段及全部 16 档分界。西侧入口四处碎面在底图呈连续过渡，未见各自独立闭合的颜色轮廓。按审阅足迹调用先前 ph01 用过的四邻域多数邻居合并，只允许同一 16 档父色带内相邻的子档接收像素。4 个选中块共 10 像素。其中一个并入 28 像素的块，另三个与相邻小块归并成 4 和 8 像素的块。

| 整图 / 框内核查 | 合并前 | 合并后 |
| --- | ---: | ---: |
| 全图四连通块 / 小块 | 276 / 186 | 272 / 182 |
| 相对 16 档基线净增的小块 | 80 | 76 |
| 框内可观测区平均 RGB 距离 | 26.5463 | 26.5468 |

710 × 231 原尺寸复看，双峰顶、峰间凹口和向右下倾的长带维持原形。框外标签、纯色 RGB 与实际边界变动均为 0。这个样本中按面积继续删会触及可追踪的斜带，保留其余待定碎面。[合并复跑](granularity/uge6b_merge/merge.py) · [工作台会话](granularity/uge6b_merge/session2.json)。

<a id="uge6b"></a>

### 独立来源首测 · Lord Howe Rise 的 P 波速度剖面

[MVP 首页](../../deliverables/geoseg_mvp_20261209/index.html) 有直达该剖面的入口。[全图前后对照](runs/granularity_lab/independent_01/comparison.png) · [原剖面与色标](runs/granularity_lab/independent_01/source/panel_with_scale.png) · [降噪底图](runs/granularity_lab/v1/uge6b/input.png) · [冻结及残差复算](runs/granularity_lab/independent_01/checks.json) · [可载入会话](runs/granularity_lab/independent_01/session1.json)。

从已有文献包选取 Uge 等（2025）第 9 页图 6b 的最终 FWI 速度模型。测区为 Lord Howe Rise，原图有独立的纵向 Vp 色标，标注刻度 2–7 km/s。此前 P0–P2 来自 Zhao 等同一幅图的三个 Vs 面板。本次从原 PDF 提取 JPEG，只截取 b 面板及其色条，旋转色条后沿用 CIE76 投影和 5 像素中值分档。[原论文](https://doi.org/10.1029/2025JB032388) · [输入哈希、裁切范围和刻度坐标](runs/granularity_lab/independent_01/source/source.json) · [实验入口](granularity/independent_input.py)。

工作尺寸 710 × 231。复用项目的标注吸收、5 像素行中值和自适应模糊，按原图位置识别速度数字、面板字母和海底台站标记。首遍遮罩盖住了部分真实等值线，收紧到印字与台站后重新生成全部候选。台站排还留有淡圆影，修补区及其三像素邻域从可观测残差统计中排除。[修补掩膜](runs/granularity_lab/v1/uge6b/repair_mask.png)。

审阅从 16 档的同色标残差开始。上部两端亮斑多，右侧双峰向右缘下倾的黄绿带在底图可追踪。先框右端 [575,35,710,117)，跨框父色块被冻结，长带变化很小。整段浅部 [0,32,710,153) 的 32 档候选恢复了较多过渡，但小于 16 像素的碎块从 106 增至 604，因此放弃。收窄到右侧黄绿带 [445,68,710,123)，保留沿肩部下倾的两层色调，接受这一轮的颜色重建。中央文字修补处未用于判定地层。[整段候选的实际边界](runs/granularity_lab/independent_01/candidates/shelf_edges.png)。

| 验收项 | 16 档基线 | 右侧局部 32 档 |
| --- | ---: | ---: |
| 框内可观测区平均 RGB 距离 | 28.00 | 26.55 |
| 整图可观测区平均 RGB 距离 | 15.79 | 15.65 |
| 全图连通块 / 小于 16 像素的块 | 188 / 106 | 276 / 186 |

本轮 2,377 个像素变档。独立回放验证，框外标签、纯色 RGB 和边界图逐像素一致，全部原 16 档分界保留。原尺寸对照中左侧槽形、深部红色体和右肩峰形保住了；框内新增的短圈影响边界可读性。结果支持这一个独立来源的局部颜色细化，尚不足以接受新增的每一条材料边界。

[三图交互对照](../../deliverables/geoseg_mvp_20261209/continuous.html) · [复跑入口](granularity/continuous_review.py) · [逐图标签、冻结掩膜与审阅记录](runs/granularity_lab/continuous_review)

MVP 的实际导出网格在 P0 为 3 档、P1 和 P2 为 4 档，原网页下方的 4–32 档按钮只改变半透明颜色预览。此次以实际网格及原代表色重建 MVP，核对三张底图与粒度实验输入逐像素相同。先看整幅残差，再核对底图、纯色重建及像素分区边。P0 关注上部舌形、下部蓝带和中央斑块，P1 关注两团蓝色间的鞍部，P2 关注左下弯顶和中央蓝带右端。原残差中的大部分亮带在细分后缩小，补绘位置的细碎内圈仍需单独看。

复用同源色标、5×5 中值处理的嵌套 16/32 档标签及各自代表色。实跑两条路径。一条从 16 档挑能顺着底图追踪的完整 32 档子块，其余原样冻结，三图登记的修补窗口全部保护。另一条从 32 档挑修补痕附近聚集短轮廓的 16 档连通父块，仅将该父块合回原代表色。后一条保留了 P1 两团蓝色和 P2 弯顶两翼更细的明暗。两条路径都核对冻结区标签与填色零变化，新增或删除的边属于同一套嵌套轮廓。

| 剖面 | MVP → 16 档局部加细 → 32 档局部合回 → 全图 32 档，平均 RGB 距离 | 全图 32 档 → 局部合回，连通块数 | 合回范围 |
|---|---|---|---|
| P0 | 24.90 → 10.56 → 6.65 → 6.47 | 61 → 50 | 17.49%，延伸到下部可辨蓝带，范围偏大 |
| P1 | 25.60 → 10.12 → 6.18 → 6.15 | 80 → 73 | 6.23%，小于 16 像素的碎块只少 1 个 |
| P2 | 26.57 → 9.62 → 5.66 → 5.65 | 107 → 83 | 1.75%，小于 16 像素的碎块从 30 减到 13 |

误差在修补掩膜及其 3 像素邻域外统计，块数统计整图。三图同源，选区由此次看图确定；颜色保真与地质材料归属分开验收。两组新候选均为像素分区，尚未用平滑曲线回填复核。已有 MVP 目录和 v1 粒度产物就绪时，执行 `uv run --locked --isolated python experiments/multiscene_boundary/granularity/continuous_review.py` 可重建离线图页和两套标签。

## 降噪基线与当前结果

原八图入口直接读取历史分区，用原始 JPG 画叠图。ph01 的 SVG 也来自原始 JPG，Fig. 5A 的最新 v6 仅作旁证。三张 newimage 的 iter5 标签有去标注历史，但该入口没有验证降噪图到分区的来源。旧版 211 条界面及其人工补点排序已撤回，保留在页末供追溯。

当前入口为每张图登记原图、裁剪范围、降噪 PNG、由它生成或复核的标签和文件哈希。精确边与固定参数 P 样条读取同一分区，审阅读取同一 PNG。读取当前结果时会核对八图齐全、逐图输入、标记适用的图与标签以及平滑参数。坐标均可换回原裁图。 [运行清单](current_cases.json) · [逐图记录与总数](runs/current_summary.json) · [人工标记](denoised_review_points.json)

| 图 | 降噪与分区来源 | 人工判断 |
| --- | --- | --- |
| newimage P0、P1、P2 | 去掉图框，使用项目的标注吸收、横向中值和轻度高斯。iter5 提供材料分档，以清理图重新估计代表色，用已有 v4 的 Lab 最近色与中值滤波重新分区。P0 取 3 档，P1、P2 各 4 档。 | P0 的十字密集处仍有插值斑，舌尖受分档影响。P1 的旧接点未重现，P2 的旧框边点在数据域外。三张图都没有内部三材料格点。 |
| paper22 Fig. 5A | 直接复用[去字降噪图](../local_boundary_evidence/preprocessed_input/shared_input.png)与[v6 重整交付](../junction_lens_20261119_v2/delivery_v6_final/report.html)。用 v6 标签重建精确边与样条，并另读 v6 曲线量测薄层。 | 右尖 x=341.5 的厚度依次为 v6 原曲线 2.17、精确边 2.00、重新平滑 2.87 px。旧版 0.98 px 的压薄结论撤回，保留 v6 参考形状。 [右尖量测](runs/denoised_02/paper22_fig5a/review_metrics.json) |
| ph01 | 裁到原图 [28,0,257,332) 的内部区域，填补 T₄，横向中值和轻度高斯之后追踪 SVG。按目视选取的 11 种层色归并矢量面，对底部明显不属于该深度的混色碎片做局部归并。独立于旧漏分标签。 | 浅紫／灰紫左右界都可见。底部橄榄层左端有一处需要保形。上部窄平行线、下缘局部重边与中央竖线遮挡仍影响解释。 [整图](runs/denoised_03/ph01_page8_panel3/review.png) · [SVG](runs/denoised_03/inputs/ph01_page8_panel3/trace.svg) |
| paper22 Fig. 6 | 针对文字和底部箭头去墨，保留黑色结构线和红色虚线，再滤波。沿历史分区内核，在 3 px 边界带内按降噪图的颜色梯度重新生长。 | 黑线转虚线处，分区折返与原图笔画之间仍有歧义。底部蓝色楔体上界也是渐变。先确认分区。 [B1](runs/denoised_02/paper22_fig6/B1.png) |
| paper23 两个裁图 | 分别处理文字与右下图例，保留断层笔画。与 Fig. 6 相同，历史结构分区提供内部种子，降噪图决定边界带内的生长。两图来自同一原图。 | 虚线附近仍绕笔画，两段红线之间的长斜界穿过空白区。两个裁图共享历史解释先验，这段延伸需要人工确认。 [J5](runs/denoised_02/paper23_fig7a/J5.png) · [Q4](runs/denoised_02/paper23_fault_guided/Q4.png) |

八图共 237 条内部界面，212 条完成拟合，20 条因过短回退，5 条因约束回退。124 个已形成的内部三材料及以上格点均保留，八图的几何校验均通过。这些数值描述固定分区上的曲线几何。遮挡处的填补、连续色带的分档和推断断层延伸仍需单独审阅。

**人工补点集中在 ph01 的一段短折返。** 原图坐标 (61,273) 和 (60,281) 两处角点到平滑曲线分别为 2.83 和 3.27 px，建议保留两角间的短段，或一起补两点。另有 12 处输入或解释复核、4 处保留对照。 [上角](runs/denoised_03/ph01_page8_panel3/H2a.png) · [下角](runs/denoised_03/ph01_page8_panel3/H2b.png)

[三张色带图和 Fig. 5A 总览](runs/current_color_panels.png) · [ph01、Fig. 6 和两张断层图总览](runs/current_structure_panels.png)

<a id="ph01-acceptance"></a>

### 实验验收：色带连通、夹层底图支持与碎片归并

后续实验比较分区版本时，先在同一降噪底图、同一材料色板上画两版纯残差，登记疑点和低残差对照，再打开底图与标签边界逐窗判读。验收记录包含以下两项，并同时追溯全图碎片来源。

1. **色带连通。** 在底图上沿带内部追踪，两侧被竖纹、文字或图框遮挡的位置单独记录。沿可见路径检查材料命中和四邻域连通块。对确实尖灭、分叉或出框的位置保留实际形状；遮挡两侧无法判断是否同层时挂起。每次带入至少一个底图可连续追踪的真实薄层作为保留对照。
2. **夹层有无底图支持。** 对每处双边或细岛，先辨认两侧材料，再沿走向检查中间是否能追踪到独立层色和两条分界。能追踪的薄带或渐尖薄舌保留；只看见一次连续过渡，可在两侧材料间试合并；图框或渐变使两种解释均成立时保留待判。合并后再看同窗残差、真实尖端、实际分界和相邻材料。残差变小、面积很小、封闭轮廓或材料 ID 相同均不足以单独决定删除。
3. **碎片来源。** 对整图的同材料四连通块逐个匹配旧版重叠像素，记录新增、拆分、保留和归并。再读整图叠边，另记附着在主面上的细齿、楔尖与跨材料误归属；这类形变可能不改变连通块总数。

**ph01 回放。** 使用锁角版和面归属修后版交付曲线回填的标签。已知历史故障，属于带对照的回放。先读两张纯残差，登记 7 个窗口（含用户指定的两处和低残差窗），再读同窗底图与叠边；右上楔尖是整图扫面时另加的形态复核。残差为固定 11 色材料代表色的 RGB 欧氏距离，显示 0–60+。[首轮纯残差](runs/ph01_acceptance_01/residual_first.png) · [选窗记录](ph01_faces/acceptance_windows.json) · [全部同窗证据](runs/ph01_acceptance_01/windows.png) · [整图回放](runs/ph01_acceptance_01/whole.png)

| 验收项 | 锁角版 | 面归属修后 | 本轮按色界合并候选 |
| --- | ---: | ---: | ---: |
| 深棕带中心命中列 / 229；采样到的连通块 | 215；4 | 229；1 | 229；1 |
| 左下橄榄至橙色之间出现第三材料的列 | 65 | 0 | 0 |
| 下部偏右及贴框出现第三材料的列 | 52 | 52 | 0 |
| 同材料四连通块总数（全图） | 49 | 20 | 18 |
| 青色薄带、中央锈棕薄舌的内部采样命中 | 5/5、5/5 | 5/5、5/5 | 5/5、5/5 |

锁角版左侧另有 2 列未检出下方橙色，单列为不可测。两份薄层对照的各自 5 个采样在三版中均落在同一连通块内。面归属修后至合并，10 条截线的薄层厚度逐一相等，两处对照的标签也原样保留。整图逐块匹配显示，面归属修后 20 块各有同材料前身，未检出由一个旧块拆出的多个新块。[可疑楔尖的像素级对照](runs/ph01_acceptance_01/wedge.png)仍有阶梯与弱色界，尖端位置保留为待判。

**下部两片均是旧夹面。** 在交付标签上，材料 9 的偏右小面占 x=120–157、123 像素；贴框小面占 x=215–228、38 像素。两版坐标、像素集合相同。底图均只显示从橄榄 10 到橙色 11 的一次渐变；贴框外的延续不可见。中央真薄舌也属材料 9，因此只选中这两个连通块。调用已有 [merge_artifact_labels](../../src/geoseg/preprocessing/label_merge.py)，设复核掩膜、四邻域、面积阈值 0，可重现按多数邻居整块吞并的候选。另按每列在已确认两侧色间寻找一次过渡，仅在原碎片内部重分配。偏右一片分回橄榄 32 像素、橙色 91 像素；贴框一片分别为 2、36 像素。[两种合并放大对照](runs/ph01_acceptance_01/right_merge.png)

| 原碎片内平均 RGB 色差 | 面归属修后 | 多数邻居整块合并 | 沿色界分还两侧 |
| --- | ---: | ---: | ---: |
| 偏右，123 像素 | 24.83 | 66.02 | 21.03 |
| 贴框，38 像素 | 18.43 | 24.64 | 24.11 |

偏右一片整块并给橄榄会明显越界。贴框处第三种代表色能拟合混色，去掉夹面反而使局部残差上升；保留“一次接触”的解释，具体落点仍有像素级不确定性。实验候选只改变这 161 个像素，全图均值 5.1928 → 5.1895。全部 5 条锁角曲线完整复用，导出 SVG 逐像素回填等于候选标签。已保存新候选，原基线和默认算法保持原版本。[候选 SVG](runs/ph01_acceptance_01/merge_candidate.svg) · [候选标签与残差](runs/ph01_acceptance_01/merge_candidate.npz) · [逐块追溯及验收量测](runs/ph01_acceptance_01/measurements.json)

从仓库根目录运行 `uv run --locked --isolated python -B experiments/multiscene_boundary/ph01_faces/acceptance.py` 复跑；加 `--residual-only` 可先生成选窗输入。

<a id="ph01-face-repair"></a>

### ph01 顶部棕带碎面、左下橄榄夹面与历史追溯

[修前修后整图](runs/ph01_face_repair_01/whole.png) · [同色标残差](runs/ph01_face_repair_01/residual.png) · [两处放大对照](runs/ph01_face_repair_01/detail.png) · [材料 SVG](runs/ph01_face_repair_01/materials.svg)

以上轮锁角后的曲线为修前基线。先在纯残差上圈定顶部及左下窗口，再沿降噪底图连续追踪色带，逐面核对原始 SVG 填色、分类和清理后的标签。以下坐标均从 229 × 332 裁图左上角计算。早期版本取原图同一裁切范围 `[28,0,257,332)`；“棕带命中”沿同一条人工描出的深棕带中心线每列取一点，“有夹面”数左侧 115 列内橄榄与橙色之间出现第三种材料的列。旧档极左侧少数列未检出橙色，已单列于历史量测。[首轮纯残差](runs/ph01_face_repair_01/before_heat.png) · [冻结选窗](ph01_faces/roi_review.json) · [历史对照图](runs/ph01_face_repair_01/history.png) · [各版来源与量测](runs/ph01_face_repair_01/history.json)

| ph01 版本 | 棕带命中列 / 229 | 左下有夹面的列 |
| --- | ---: | ---: |
| 早期存档分区（curated） | 225 | 0 |
| 早期 SVG 局部补分（ph01_repair_02，精确边） | 225 | 0 |
| 降噪后整图重分区（denoised_01，精确边） | 217 | 111 |
| denoised_02，精确边 | 216 | 75 |
| denoised_03，精确边 | 216 | 67 |
| denoised_03，平滑边 | 215 | 65 |
| 上轮锁角曲线 | 215 | 65 |
| 本轮修后曲线 | 229 | 0 |

**退化发生在分区。** 早期 SVG 局部补分沿用已有材料接触，只补原来漏掉的浅紫分层；它保持了这两处接触，但仍合并了中部的灰棕和锈棕。后来的流程在降噪图上重新追踪整幅图，把每个矢量面整体分给 RGB 最近的材料样本。竖向色偏穿过拱顶，过渡处的填色会更像其他材料；同时一个 SVG 面本身也可能横跨两个真实材料。流程没有检查色带能否从竖纹两边接上，或上下两层之间是否真的多出第三层。复演原分类、3 × 3 中值、下部材料限制和小片清理，逐像素还原了修前精确分区。三个降噪版本共用相同降噪图和去标注掩膜。早期版与整图重分区版同时改变了输入和归属方式，单从两版对照无法估算降噪本身的贡献。

- **顶部。** 底图上的深棕带可以穿过约 x=118 和 149 的竖纹，沿右侧弯折延续。原分类把面 48 整面归给橄榄色，面 26、60 则跨过真实色界。对 48 纠正归属，对跨界面按底图拆分，同时把两翼夹在两种已知材料之间的细片分还相邻层。原来沿带采到的四个连通块合为一个；右侧真实橄榄楔的核心面 159 全部 417 个像素保留，楔尖起点约 x=169，仍有像素级不确定性。
- **左下。** 面 352、343 的橄榄／橙色过渡像锈棕色，而下部过滤允许材料 9（锈棕）保留，使同一次颜色过渡产生两道分界。按底图恢复橄榄与橙色直接接触，保留下缘朝左伸出的短尖。x=118–158 和 214–228 的另外两处窄面在此次左下窗口外，留待独立复核。[矢量面编号及归属图](runs/ph01_face_repair_01/face_owners.png) · [逐面操作、保护区及验证](runs/ph01_face_repair_01/face_audit.json)

**几何与颜色复核。** 精确标签共改动 1,519 像素（顶部 1,263，左下 256）。用重建曲线回填后，76,028 个像素中心里有 1,531 个相对锁角版改变材料。原先 5 条带锁点的曲线保留完整顶点序列，含 W4 在内的 10 个锁点位移均为 0。两版沿用同一组 11 个材料代表色和 RGB 色差色标 0–60+；全图平均色差 5.3031 → 5.1928，拱顶放大窗 15.095 → 13.801，左下大窗 4.726 → 4.699。导出的 SVG 按像素中心回填与最终标签完全一致。新画的局部边沿精确分区，放大后可见像素台阶。本轮修复使用 ph01 上人工核实的层序与范围，默认算法保持原版本。[量测与锁点](runs/ph01_face_repair_01/metrics.json) · [共享曲线](runs/ph01_face_repair_01/curves.npz) · [最终标签与残差数组](runs/ph01_face_repair_01/pixels.npz)

从仓库根目录可复跑三步：

```powershell
uv run --locked --isolated python -B experiments/multiscene_boundary/ph01_faces/history.py
uv run --locked --isolated --with resvg-py==0.5.0 --with vtracer==1.0 python -B experiments/multiscene_boundary/ph01_faces/repair_faces.py
uv run --locked --isolated python -B experiments/multiscene_boundary/ph01_faces/deliver.py
```

<a id="ph01-corner-pass"></a>

### ph01 整图尖角保形与分段平滑

[修前、修后整图](runs/ph01_corner_pass_01/whole.png) · [同色标残差图](runs/ph01_corner_pass_01/residual.png) · [三个修改部位放大](runs/ph01_corner_pass_01/corners.png) · [全部候选窗与平缓对照](runs/ph01_corner_pass_01/scan_windows.png)

修前使用上一轮六点已补的整图曲线，沿用同一降噪图、材料代表色和 RGB 欧氏残差。独立审阅者只看纯残差，按六个水平带横扫全幅，先登记 20 个疑点窗、5 个平缓对照窗，再逐窗对照底图、精确分区边和修前曲线。旧 W4 对应本轮扫描清单 W14；两个名称指向同一折返。在 2 条界面设置 4 个新增锁点，每个锁点两侧独立拟合原有三次 P 样条，保持原参数与局部两端的既有位置。长舌的两端分别局部拟合，中间长边保留。[残差首轮记录](ph01_replay/corner_residual_scan.json) · [逐窗判断](ph01_replay/corner_review.json) · [锁点与截线](ph01_replay/corner_locks.json)

| 部位 | 新锁点（降噪裁图 x,y） | 各点距修前曲线 | 同窗平均 RGB 残差，修前 → 修后 |
| --- | --- | --- | --- |
| W4 灰紫／棕灰双折 | (73,170)、(77,182) | 1.34、1.88 px | 5.403 → 5.304 |
| 棕舌右上尖 | (102,186) | 2.76 px | 4.046 → 4.039 |
| 棕舌左下折返 | (80,221) | 2.27 px | 4.369 → 4.347 |

W4 在 y=169.5、180.5 两条截线之间的横向折返幅度为精确边 4.00 px、修前 1.07 px、修后 3.60 px。锈棕长舌的形态可见，真实尖端落在哪个像素仍受渐变影响，此处以已有精确边为约束。上方多材料楔尖、中央竖纹遮挡、顶部碎面和左下橄榄层重边均单列待判。原六点仍在曲线上，5 个对照窗内标签均无变化。38 个像素中心改变材料归属，全图均值 5.3049 → 5.3031；材料邻接对、各材料连通块数保留，整图几何校验通过。[逐项量测](runs/ph01_corner_pass_01/metrics.json) · [修后曲线](runs/ph01_corner_pass_01/curves.npz) · [修后标签和逐像素残差](runs/ph01_corner_pass_01/pixels.npz)

从仓库根目录执行 `uv run --locked --isolated python -B experiments/multiscene_boundary/ph01_replay/corner_pass.py`，可从已冻结的审阅和锁点记录重建本轮结果。

<a id="ph01-full-replay"></a>

### ph01 整图盲查与实际补点

<a id="ph01-residual"></a>

**尖角保形复核。** [尖角从精确边到平滑、补点的逐段对照](runs/ph01_full_replay_01/residual/corner_stages.png)将残差所指的 W2–W5 与左翼两段已核实折返并列。左翼及 W5 上缘的六个控制点均在原精确分区边上，固定参数平滑后偏离 1.26–3.27 px。W4 双折的短反向边在平滑后变浅，补点版沿用了这段平滑线；W2 楔尖在精确分区中已偏钝，W5 下缘的重边也在平滑前存在。ph01 的交付复核应比较短段的转向和尖端的伸出程度，并记录底图对尖端位置的支持范围。

**补后整图的残差审计。** 上一轮仅从底图和几何叠图找问题，所报距离衡量曲线对指定点或既有分区边的贴合。现补上颜色重建检查。对保存的共享曲线在像素中心重建标签；精确曲线能逐像素还原输入标签，平滑曲线覆盖全部 76,028 个像素且无重复归属。固定使用原分区各材料在降噪图上的 RGB 中位数，逐像素算重建色与降噪色的欧氏距离。图例上限 60，统计保留原值。先给独立审阅者纯残差图，锁定五窗与一个低残差对照，再打开同窗底图、边界和重建图。[纯残差](runs/ph01_full_replay_01/residual/heat.png) · [全图与色标](runs/ph01_full_replay_01/residual/whole.png) · [第一遍选窗记录](ph01_replay/residual_windows.json) · [同窗核对](runs/ph01_full_replay_01/residual/windows.png)

| 残差选窗 | 平均 RGB 色差 | 降噪图与边界复核 |
| --- | ---: | --- |
| W1 顶部密集亮带 | 15.10 | 一条连续棕带被短横断边截成多个面。局部深浅变化可见，多条独立材料边缺少支持，优先核对面归属。 |
| W2 上部楔尖 | 8.48 | 异常集中在多条色带靠拢处，棕色楔尖被描成圆头。尖端向上逐渐变淡，是否与另一支相接仍待定。 |
| W3 中部锐折与竖纹 | 7.86 | 亮线沿棕灰／灰紫接触，在跨层竖纹附近变亮。接触可见，纹内精确位置存疑。 |
| W4 左翼双折 | 5.40 | 色差集中于一条窄的过渡带，现线随可见折返变化。单凭这条亮带不足以增加界面。 |
| W5 左下上下折返 | 8.33 | 上缘已补点，下缘仍有两支曲线围成小袋，而底图只清楚显示一条橄榄／橙红接触，优先核对重边。 |
| 低残差对照 | 1.74 | 对照窗落在连续的棕色层内，单色重建与底图接近。 |

补前与补后仅 44 个像素中心改变归属，整图平均色差 5.325 → 5.305，P95 为 23.85 → 23.62。全图均值不足以排除上表中的局部问题。重建贴色也可能留下冗余分界，因此保留叠边检查。此轮未修改分区或曲线。[全图、修补区及逐窗统计](runs/ph01_full_replay_01/residual/metrics.json) · [原尺度像素数值](runs/ph01_full_replay_01/residual/pixels.npz) · [复跑脚本](ph01_replay/residual.py)（加 `--heat-only` 只生成首轮审计输入）。

[补前补后整图、局部放大与计时](runs/ph01_full_replay_01/index.html) · [冻结的盲查记录](ph01_replay/blind.json) · [逐项核对和处置](ph01_replay/judgment.json) · [控制点](ph01_replay/edits.json) · [已保存的整图曲线](runs/ph01_full_replay_01/curves_after.npz)

使用当前 denoised_03 的 229×332 降噪裁图、SVG 修复标签和固定 P 样条。独立视觉审阅者先只看无历史标记的整图，自行放大，记录 9 条疑点后封存。随后同一审阅者核对当前六处 H 系列标记和上轮左下 S1 真实尖端。H2a、H2b 的上下角在盲查中成对命中；H5、S1 命中同一特征；H1 找到同一折返但未点中历史标位，H6 只重叠到上部双线现象，H4 未单独指出，核对后仍保留。上轮右侧注入伪刺未带入本轮底图。

| 补点位置，降噪裁图坐标 | 各控制点到补前曲线的距离 | 局部精确分区边顶点到曲线的平均距离，补前 → 补后 |
| --- | --- | --- |
| 左翼蓝灰／浅紫 (41,90)、(43,103) | 1.26、1.50 px | 0.57 → 0.38 px |
| 左翼浅紫／灰紫 (57,136)、(62,146) | 1.82、2.10 px | 0.79 → 0.47 px |
| 左下锈棕／橄榄 H2a、H2b (33,273)、(32,281) | 2.83、3.27 px | 1.20 → 0.43 px |

执行者在三条共享曲线上各插入两处指定角点，在两侧已有曲线之间以折线重建短段。保存后六处控制点均落在曲线上。逐数组比对只有这三条平滑曲线改变；每段编辑范围均无相邻界面穿入。表中平均距离以同一局部框内的精确分区边顶点计算，不能当作地质真值误差。顶部色带、拱顶碎面、下缘重边和左下裁边细条待查分区；S1 下缘仍有双线，中央竖纹遮挡处待解释。[三段几何量测](runs/ph01_full_replay_01/metrics.json)

找问题 40.4 秒，判断 89.8 秒，录入、保存和复核修改 35.4 秒，三段合计 165.5 秒。为一次视觉 agent 盲查、同一 agent 核对、执行 agent 补点的墙钟实测；包含阶段内工具调用。两次审阅各截至判断完成，交接等待、前期工具准备和整理记录另计，尚无真人操作计时。[原始起止时间](runs/ph01_full_replay_01/timing.json)

从仓库根目录依次执行 `python -B experiments/multiscene_boundary/ph01_replay/replay.py` 和同目录的 `report.py`，以锁定的观察、坐标和时间记录重建输出。

<a id="local-relocation"></a>

### ph01 与 Fig. 5A 局部重定位

[四窗对照图、盲选与量测](runs/routing_trial/local_relocation_01/index.html) · [精确网格量测](runs/routing_trial/local_relocation_01/metrics.json) · [两次独立读图记录](runs/routing_trial/local_relocation_01/votes.json) · [可动区与来源校验](runs/routing_trial/local_relocation_01/manifest.json)

沿用上轮的四个窗口、降噪图与初始标签。原边、整窗重定位均与上轮逐像素相同。局部候选复用同一重定位算子，先在降噪图上找有色界支持的两端，再只开放两端之间偏离色界的短段。定位只读底图、当前标签和掩膜。注入前的参考边仅供事后量测。两位独立视觉审阅者各看一套换序的匿名候选，均未看到可动区或参考边。

| 窗口 | 原边 | 整窗重定位 | 局部重定位 | 两次盲选 |
| --- | --- | --- | --- | --- |
| Fig. 5A 伪刺 | 中心向下 9 px | 向上 1 px，左、右邻边分别改 45、38 条 | 向上 2 px，左、右分别改 0、3 条 | 均选局部，整窗抬高了较长一段邻边 |
| ph01 伪刺 | 中心向下 9 px | 向下 1 px，左、右邻边分别改 15、21 条 | 向下 1 px，两侧均为 0 条 | 均将整窗与局部评为等价，代表票均选整窗 |
| Fig. 5A 真尖 | 最右端 x=346 | x=341，短 5 px | x=346，末端 1 px 厚度保留 | 原边与局部逐像素相同，两位均排除整窗 |
| ph01 真尖 | 最下缘 y=302，末行占 x=16…20 | 高度相同，末行占 x=17…20 | 高度和五列末端均保留 | 两位均选整窗，认为下方的重复轮廓更少；选中的末行左端缩短 1 px |

邻边按五个注入列之外、两侧像素同处左邻或右邻区域的单位网格边计数，包含移除和新增。按标签像素数，Fig. 5A 邻区改动从 42 降至 1，ph01 从 12 降至 0。四窗局部可动区之外均为零改动。沿用上轮整窗判据，局部候选在 ph01 伪刺窗通过，Fig. 5A 伪刺窗部分通过，两处真尖因未触发移动而通过保形检查。这一轮复用了两张已知图和人工注入伪刺，定位规则只覆盖能按列追踪的缓斜界面，不能据此估计新图或陡倾界面的成功率。

Fig. 5A 局部解的可动区边缘有三条新增的错误像素边，降噪裁图坐标为横边 (99,104)、竖边 (96,104) 和 (102,105)。ph01 局部解的剩余两个错分像素都在注入区内，接缝没有残余边错。

在仓库根目录依次用 `uv run --locked --isolated python -B` 执行 [生成候选](routing_trial/local_relocation/run.py)、[几何量测](routing_trial/local_relocation/measure.py)、[解码盲选并生成报告](routing_trial/local_relocation/report.py)。[局部可动区规则](routing_trial/local_relocation/local_band.py)仅在实验中调用。

<a id="ph01-transfer"></a>

### ph01 独立图源的真假尖端盲选

[并排图与按窗解码](runs/routing_trial/transfer_ph01_01/index.html) · [三候选量测](runs/routing_trial/transfer_ph01_01/metrics.json) · [独立选择及理由](runs/routing_trial/transfer_ph01_01/results.json)

取 Gui 等《Journal of Geophysics and Engineering》的 Fig. 8（DOI 10.1093/jge/gxae117），与 Fig. 5A（DOI 10.1016/j.epsl.2020.116700）来自不同论文。沿用 ph01 的当前降噪图、SVG 修复标签和上轮冻结算子。保形窗沿用此前只看原图时登记的 S1 橄榄色／橙色接触，原裁图约 (43,302)，对应降噪裁图约 (15,302)。右侧另取棕色／橄榄色接触，在 x=175…179 的标签列依次加入 3、6、9、6、3 px 向下偏移，共改 27 像素。两个可编辑窗位于上轮 ph01 盲选窗之外，均无修补像素。ph01 曾用于历史开发；来源独立性限于与 Fig. 5A 的比较。[原图 S1 锁定记录](../anchor_confidence_20261119_sop/singularity_benchmark_02/source_audit/source_features_frozen.json) · [图源与输入哈希](runs/routing_trial/transfer_ph01_01/manifest.json)

| 窗口 | 原边 | 去尖刺 | 重定位 | 两位匿名读图者 |
| --- | --- | --- | --- | --- |
| 右侧人工伪刺 | 五列偏移 +3、+6、+9、+6、+3 px | +3、+6、+7、+6、+3 px | 0、+1、+1、0、0 px。棕色／橄榄色接触不再向下折返 | 均单选重定位，均同意采用 |
| 左下橄榄色真实突出 | 最下缘 y=302；末行占 x=16–20 五列 | 最下缘 y=302；末行占 x=17–20 四列 | 最下缘 y=302；末行占 x=17–20 四列，x=18.5 处从 y=298 向下的厚度仍为 4 px。全窗与原标签有 80 像素不同 | 均单选重定位，认为原边与去尖刺候选在尖部下方多绕一层，底图能连续追踪到一条色界 |

本例局部可辨的真尖保留，末行左侧减少 1 像素。沿用上轮严格整窗指标，两处选中的结果均未通过：伪刺窗面积误差从 27 降至 14 px，缺失与新增像素边从 28 增至 44；真尖窗要求分区完全保持，实际改动 80 像素。相同固定样条在伪刺中心截线的相对偏移约 +0.25 px，该数值是在拟合后分别对照拟合参考所得。两窗都选了同一种修法，本轮不能证明盲选优于固定重定位。与 Fig. 5A 对照，同为重定位，在 Fig. 5A 会使灰色薄尖提前闭合 5 px，那里两位读图者均排除了它。

复跑时从仓库根目录用 `uv run --locked --isolated python` 依次调用 `experiments/multiscene_boundary/routing_trial/transfer_ph01/` 下的 `prepare_transfer.py`、`measure.py`、`report_transfer.py`。[上一轮 Fig. 5A 并排图](runs/routing_trial/postselect_01/focus.png)

<a id="postselect-trial"></a>

### 三候选修后盲选与尖端判别

[Fig. 5A 修前与修后选法并排图](runs/routing_trial/postselect_01/focus.png) · [13 窗解码报告](runs/routing_trial/postselect_01/index.html) · [原始盲选](routing_trial/postselect/primary.json) · [换序复核](routing_trial/postselect/replicate.json)

沿用上一轮 13 个已定位窗口。每窗只生成原边、3×3 去尖刺、3 px 带内重定位三种结果，同一冻结版本重跑 39 份标签，逐像素对上轮存档，并检查可编辑框外和修补掩膜内的标签。两位全新视觉 agent 分别看降噪图、整图上下文、掩膜和 3 张无方法名的界面叠图。两份图包的案例编号不同，每窗的三个方法也全部换列。不给参考边、误差、修前选择或历史结论。决策分别记录首选、目视等价候选和是否需要交人工。主要比较口径预先选定为 R6 截线相对参考的偏移，以及 D2 右尖位置和最后半像素处的厚度。样条之后的曲线与原始精确边分列。

| 位置 | 上轮修前选法 | 本轮修后盲选 | 参考边、样条和色差的复核 |
| --- | --- | --- | --- |
| R6 人工插入的向下尖刺 | 两位都选去尖刺，中央截线偏移由 +9 变成 +7 px | 两位均单选重定位。底图接触线缓慢下倾，另外两条候选向下探入粉色材料后又返回 | 向下尖刺消失，中央精确边高出参考 1 px。再拟合后偏移由上轮的 +4.18 变为 −0.66 px。整窗严格门槛仍未过；主盲选的叠图色差均值还从 11.30 略升到 11.35。 |
| D2 已审阅透镜右尖 | 两位都选原边 | 主审选去尖刺，换序复核选原边。两位均把它们列为等价，均排除重定位的提前闭合 | 原边与去尖刺逐像素相同。尖端 x=346，x=345.5 处仍厚 1 px；重定位会退到 x=341。固定样条将保留的末端截面减到约 0.45 px，属于后续曲线拟合。 |

两位在同样 5 窗交人工，其余 8 窗选中相同的标签几何。交人工的包括 3 处漏界面和 2 处遮挡。本轮菜单没有能新增分区的动作；例如 K7 在上轮可以用补分区修好。本轮也遗漏了 ph01 中央 T8 的解释歧义，两位均同意采用所选边。沿用上轮严格口径，若交人工即冻结原边，整图留出仍是 3/8 通过；两次同图盲选没有增加独立测试图的数量。R6 与 D2 分别检验人为注入的几何错误、对出版图中一处绘制结构的保形，不能外推为自然地貌尖刺识别率。

**与以往真假尖刺判别的关系。**

- 将旧筛查器原样用于本轮 6 份 Fig. 5A 边界。在 4、8、16 px 弧长尺度，R6 人为尖刺的顶点转角约为 143°、153°、111°，三个尺度都通过旧门槛；去尖刺后仍有 117°、131°、83°，重定位后框内没有持续转角提名。D2 原边和去尖刺的真薄尖均由多材料交点提名，位于 x=346；错误的重定位结果同样会给提前闭合的 x=341 提名。旧筛查器能提示“这里有转折或接点”，两侧材料在底图中的延伸才有助于判断其位置与形状。[历史检测器复算图](runs/routing_trial/postselect_01/historical_probe.png) · [局部与整图逐点记录](runs/routing_trial/postselect_01/historical_probe.json)
- 在 R6 尖刺所在的五列单独统计，距离原图暗线 2.5 px 内的有效边段依次是原边 6/24、去尖刺 4/18、重定位 5/5；若统计整条界面，原边也能达到 231/249。D2 的三项候选在该框内都靠近暗线，需追踪灰层上下缘在哪里会合。这里的暗线量测仅为盲选结束后的原图证据复核，候选和盲选输入都用降噪基线。
- 折返检测器在合成真 V 角、真薄层尖灭、假 U 形凸起和假回折上各报 1 处。它能定位值得检查的转折，四者要用不同操作。[Layer 2 F 的逐例结果](../layer2/results/f_hairpin_summary.md)
- Fig. 5A 旧筛查从 21 处几何提名中确认 4 个伪角、3 个可用特征邻域、14 处证据不足，最终固定端点为 0。稳定跨尺度的台阶仍可能与底图相反；图像支持尖端存在，也可能不足以确定尖端的精确坐标。历史报告中出版矢量目录的 R6 是另一套编号，与本轮人工插入的 R6 尖刺无关。[原筛查记录](../anchor_confidence_20261119_sop/singularity_screen_01/final_report.json)
- 真尖与圆顶在遮挡后可以留下逐像素相同的观测。ph01 的历史开关对照也有三种情况：橄榄色转折与紫棕错台在基线已可辨，筛选没有新增有效约束；另一处浅紫接触在上游已丢失。这两类情况分别需要暂缓判断和回到分区。[遮挡合成反例](../anchor_confidence_20261119_sop/exploration_03/e3_review.json) · [ph01 历史回放](../anchor_confidence_20261119_sop/singularity_benchmark_02/feature_outcomes.json)
- 判读时沿同一对材料从两侧接近尖部。尖灭处能看到材料本身逐渐收窄；分割伪刺则是当前边界离开可追踪的材料接触、又折回同一条线上。若平缓与急转两种路径都可解释剩余像素，就只标不确定范围。这是对图上可见结构的判别，不能从截图独立验证野外地质形态。[已有判读方法与适用条件](../anchor_confidence_20261119_sop/local_explanations_20261120/batch_delivery/method_card.json)

复跑使用现有三组对照输出和两份已锁定的视觉选择。依次执行目录 `experiments/multiscene_boundary/routing_trial/postselect/` 下的 `prepare_boards.py`、`historical_probe.py`、`report.py`、`render_focus.py`，均从仓库根目录用 `uv run --locked --isolated python` 调用。[候选重放与盲图生成](routing_trial/postselect/prepare_boards.py) · [旧检测器复测](routing_trial/postselect/historical_probe.py) · [结果汇总](runs/routing_trial/postselect_01/results.json)

<a id="routing-trial"></a>

### 局部边界修正的三组对照

[逐窗三组并排看图](runs/routing_trial/v1/comparison.html) · [指标与全部候选](runs/routing_trial/v1/index.html) · [独立盲审及选法对照](runs/routing_trial/v1/adjudication.csv) · [整图样条截面](runs/routing_trial/v1/geometry/comparison.png)

**设置。** 同一局部、同一降噪图、同一组修法。固定组始终用 3 px 带内重定位。独立审阅者组和自主视觉组各由一位 agent 在候选运行前看匿名图包，选补界面、重定位、去尖刺、保留或转人工。两组都只看现有轮廓、降噪底图、修补掩膜与上下文；另设看过既有审阅参考的辅助组。修后由第三位 agent 看匿名候选，再与逐像素量测对照。窗口由实验提供，考察已找到疑点后如何修。没有实际地质专家参与选法或计时。

开发为 ph01 整图的 5 窗。留出 Fig. 5A（5 窗）、Fig. 6、newimage P0 和 paper23 Fig. 7A（各 1 窗），共 8 窗、4 张完整来源图、3 个来源组。Fig. 5A 与 Fig. 6 都列入留出。历史算法已用于部分同源图，本轮在留出图上没有调整参数。13 窗含 7 处在真实标签上加入的可控缺陷、2 处相同降噪输入的历史版本回放、1 处已审阅透镜尖端和 3 处遮挡或缺证区域。掩膜只表示预处理位置，遮住 ph01 中央接触的结构笔画不一定在掩膜内。[输入清单与框坐标](runs/routing_trial/v1/manifest.json)

| 组别 | 开发严格达标 | 整图留出严格达标 | 留出 5 个待修窗中，修后盲审认为充分修好的数量 | 留出保留尖端／两处转人工 |
| --- | ---: | ---: | ---: | ---: |
| 固定重定位 | 1/5 | 0/8 | 3/5 | 0/3 |
| 独立审阅者先选 | 1/5 | 3/8 | 1/5 | 3/3 |
| 视觉 agent 自主选 | 1/5 | 3/8 | 1/5 | 3/3 |

两组选法在留出 8 窗逐一相同。看过参考的辅助组在开发为 2/5，留出同为 3/8。严格要求面积错分、额外与缺失的像素边总数均至少减半，且 1 px 容差的边界 F1 ≥ 0.90。保留尖端要求分区相同，遮挡要求明确交给人工。三组在留出 5 个待修窗均为 0/5 严格达标。盲审能辨别某个转折或尖刺是否修好，整窗精确像素边还会计入整段偏移一个像素的代价。两项分别报告。

| 窗口与问题 | 同输入两组选法 | 修法逐一运行后看到的差异 |
| --- | --- | --- |
| ph01 K7，紫色斜界漏分（开发） | 审阅者重定位，自主组选补分区 | 3 px 带无法从方形绕行处够到斜界，补分区找回整段，严格达标。另一个开发窗 A4 恰好相反，审阅者选重定位修好偏移，自主组选保留。两组总数相同但错因不同。 |
| Fig. 5A R6，窄尖刺（留出） | 都选去尖刺 | 整图精确边在同一截线的偏移由 +9 变 +7 px。重定位后为 −1 px，盲审认可，整窗严格指标仍未通过。后续固定样条会把残余 +7 压成 +4.18 px，因此应同时检查精确边。 |
| Fig. 5A D2，真实薄尖（留出） | 都选保留 | 重定位把最右端从 x=346 拉回 x=341。保留能锁住原尖；后续样条在 x=345.5 处仍将 1 px 厚度压到 0.45 px。 |
| Fig. 5A J5，透镜上边缺失（留出） | 都选补分区 | 可观测区叠图 RGB 欧氏残差均值从 27.39 降至 9.44。上边只接回一段，下边出现重线。遮挡掩膜内原有 312 个缺陷像素被冻结。即使把可编辑像素完整还原，冻结接缝仍产生 64 条错边。 |
| Fig. 5A C8 与 Fig. 6 V1，走偏（留出） | 都选重定位 | C8 的面积误差由 178 降至 37 px，盲审认为主体修好。V1 由 156 降至 80 px，线仍贴在深色笔画一侧。两者都未过严格门槛。 |
| Fig. 5A B9，v5 左尖与 v6 有差异（留出） | 都选保留 | 盲审偏好重定位后的接合位置；整窗对 v6 的面积误差由 60 增至 98 px。这个回放同时暴露目视取舍与参考边逐像素对齐的差别。 |
| P0 F4 与 paper23 H7（留出） | 都选转人工 | 一个被密集十字覆盖，一个在近乎同色区延伸。均无唯一参考路径，正确交接单独计分。 |

严格指标下，13 窗中有 6 窗至少有一个现有动作能通过。两位同输入选法者各命中 4 窗。余下 7 窗的修法均未达标，其中 G3 和 J5 受冻结接缝影响；把所有可编辑像素贴成参考标签也不能达标。参考是先前审阅结果，不能由这些数值推断地质真值准确率。[冻结区域诊断](runs/routing_trial/v1/reference_paste.json) · [保护区及残差复核](runs/routing_trial/v1/verification.json)

T8 是盲审一致性的反例。保留与转人工的轮廓逐像素相同，匿名审阅对两幅分别记作“未变”和“存疑”，两位同输入选法者都选择保留。该窗的得分取决于是否明确标出遮挡处需人工解释。选法的置信度是单次代理自报，实际编辑工时未测。

**历史算法与复跑。** 重定位沿用八图结构图的冻结内核与 RGB 梯度分水岭，带宽 3 px；补界面调用现有按色聚类及连通分量分割，去尖刺使用 3×3 类别多数。另把局部结果嵌回整张 Fig. 5A，用之前的共享精确边和同参数 P 样条复测 R6、D2。Fig. 5A 的 v5/v6 共用一张降噪图，ph01 历史回放的两版也使用逐字节相同的降噪图。主报告、盲审对照表、冻结诊断、整图截面、并排图页和核验记录均已从入口复跑，六份产物与首轮逐字节相同。[候选算子](routing_trial/operators.py) · [数值口径](routing_trial/evaluate.py) · [几何复测](routing_trial/geometry_check.py)

在仓库根目录依次运行；复跑沿用本轮锁定的人工代理选法与盲审记录。

```powershell
uv run --locked --isolated python experiments/multiscene_boundary/routing_trial/prepare.py
uv run --locked --isolated python experiments/multiscene_boundary/routing_trial/evaluate.py
uv run --locked --isolated python experiments/multiscene_boundary/routing_trial/geometry_check.py
uv run --locked --isolated python experiments/multiscene_boundary/routing_trial/verify_trial.py
```

### 分区粒度实验

实验入口 [granularity/run_lab.py](granularity/run_lab.py)。以共享色标上的固定区间为单位，比较 4、8、16、32 档，额外用 64 档检测收益是否继续。全图等分、多一遍空间中值、区域低残差冻结三类方法共用降噪图。核对以下假设：

1. 在连续色带内，增加档位会改善颜色重建，新增界面中可能同时出现有依据的细带和纹理闭环。
2. 先冻结已有低残差区域、再对其余区域细分，可能用较短的边界达到接近均匀细分的颜色误差。另比较从 16 档起步，在平缓局部尝试退回 4 档的方案。
3. 修补区内的低残差只能说明重建接近插值颜色。对比修补区外、掩膜及其 3 像素邻域，并单列有真值的合成窄层与透镜实验。

三图的九个[视觉观察窗口](granularity/reviewer.json)在结果生成前确定。色块与降噪图的逐像素 RGB 欧氏距离为主残差，另保存 50% 透明叠图的距离和 Lab ΔE76。人工审阅与残差分别记录。

#### 第四项的方案与工作范围

三张连续速度剖面已配准到 Zhao 等（2023）的 Fig. 7c–e，使用同一发表色标。P1 看清晰色带，P0 看遮挡，P2 检查弯曲过渡。三图来自同一幅图，下面的档位范围只适用于这组输入。断层线图、离散岩性图和已有 v6 控制曲线各有自己的结构依据。[色标与配准记录](granularity/newimage_fig7_source.json) · [逐图对照与残差热图](runs/granularity_lab/v1/report.html)

| 决策 | 已有证据 | 建议的验收办法 |
| --- | --- | --- |
| 全图从几档起步 | 全图均匀 8 档的三图平均 RGB 残差各为 19.1–19.7，16 档为 10.6–11.1。已知边界的合成图中，8、16、32 档的边界 F1 分别为 0.679、0.709、0.565。 | 以 8 档看主体、16 档检查薄带。32 档作为遗漏检查，64 档作压力对照。档数代表色标等分数，地质层数需另行解释。 |
| 先清碎块还是继续细分 | 16 档在色标位置图上先做中值滤波，三图的连通块由 78–88 降到 26–39，平均颜色误差变化不到 0.03。直接从 16 升到 32 档，块数增至 163–268，三图边长均接近翻倍。 | 在同一粒度先比较已有清理方法。主审和独立审阅者分别在固定窗口标出新增且可沿底图追踪的界面、重复线和短碎片。 |
| 局部变粗、变细分别怎样做 | 从全图 16 档出发的候选首轮冻结约 69%–73% 的面积。P0、P1、P2 回到粗 4 档的像素分别有 283、0、16,960 个。该候选最后的总边长仍接近均匀 32 档。 | 平缓区允许把相邻 16 档合回全色标的 4 档。对遗漏的窄带，另试在一个 16 档区间内再切 2 或 4 份，相当于该处使用 32 或 64 档精度。两种操作分别记录。 |
| 何时交给人工 | P0 修补密集区的面板坐标 (232,117)，两种冻结候选平滑后均有相关曲线离原接点约 3.60 px，局部几何校验仍通过。 | 先核实原图上这个连接是否有依据。确认连接后再锁共享点。区分建议补点、解释存疑和实际人工操作次数。 |

**每轮是否接受。** 使用核对过来源的降噪图与修补掩膜生成候选。先用各区代表色重建，逐像素计算与降噪图的 RGB 欧氏距离，再核对同一透明度的 overlay 残差。修补像素和周围 3 px 的结果单列。两名审阅者先独立看叠图，再对照残差热图。只有未遮挡区能追踪到新增结构、重建误差改善且没有破坏共享接点或薄层尖端时，才接受新增边界。降档则要求主要轮廓保留、色差代价可接受且边界确实减少。上一轮确认的区域锁定标签与代表色。没有候选同时满足条件就停止，记录失败原因。对于大面积连续渐变，可保留连续速度场并单独输出少量解释界线。

独立审阅者在看指标和解码之前，P1、P0 都首选先做空间中值的 16 档。P2 只取主带时首选 8 档，若要保留右侧短蓝舌则选中值 16 档。主审在 P2 也观察到 8 档已勾出左侧蓝带弯顶，继续细分产生多条平行内圈。P2 的中值 16 档有 1–3 处待复核，两种冻结候选各有 3–5 处。固定窗口中没有可直接确定要补的点，遮挡区的连接仍需解释。两个局部窗口沿用同参数样条的 18 组几何校验均通过，另行量测暴露了上述 P0 接点偏移。

边界复杂度同时记录连通块数和内部边长。人工代价先用固定窗口及全图可见疑点数、建议补点数，实际工时需由同一审阅流程计时。比例和阈值目前均为实验参数。[逐图数值](runs/granularity_lab/v1/metrics.csv) · [合成真值](runs/granularity_lab/v1/known_reference/metrics.json) · [盲审意见和坐标](granularity/reviewer.json) · [曲线审计](runs/granularity_lab/v1/curve_audit/summary.csv)

加入新增边长代价并限制修补区细分后，P0 只剩 13 个连通块，整图残差升至 17.14；中值 16 档为 26 块、11.12。按整个连通区决定是否停止，可能把附近仍有观测支持的细节一起舍弃。下一次对比宜仅缩小候选区域，在同一条可追踪的色带两端设固定窗口，检验能否保住细带并减少待复核点。该候选尚未与前两种冻结法做同一轮匿名视觉排序。

从仓库根目录复核时，以 `uv run --locked --isolated python experiments/multiscene_boundary/granularity/<脚本>` 调用。依次运行 `run_lab.py --stage uniform`、`run_lab.py --stage adaptive`、`guarded.py`、`known_reference.py`、`render_comparison.py --adaptive`、`curve_audit.py`、`verify.py` 和 `report.py`。匿名图的 X1、X2 对应两种最初冻结法。新增边长代价候选的叠图和热图在各面板的 guard32 条目中。

#### 初始方案与对照口径（色标已找回）

问题是同一张连续色带图从 4 档细分到 8、16、32 档时，新增的界面在哪里、是否有可辨认的图像依据、是否增加人工修线。K 表示色标区间数。同一档可出现多个不相连的区域，某些档也可能为空。

- **选图与来源。** 主例选 newimage P1，复用[八图实际降噪输入与掩膜](runs/denoised_02/inputs/newimage_p1/lineage.json)。P0 作为同组遮挡压力例，单列十字密集区。两例使用同一原图色标。P1 现有四档由 iter5 材料代表色产生，另列作历史参照。归档脚本指向整图 `newimage.jpg` 底部色标，本次在当前仓库按文件名未找到该整图或能与其配对的色条。开跑前从原始材料核实色条、方向、刻度和 panel 对应关系。若无法恢复，主对照改用能核实同源色条与降噪输入的连续剖面。历史 Fig. 6 的 16 档来自另一组 profiles，须独立核对来源。
- **生成四档。** 先将每个降噪像素用 Lab 色差投到同一条有序色标，得到一次性的色标位置图。保留颜色匹配误差、相近颜色对应多个位置的歧义及修补掩膜。若刻度可校准则按同一物理范围等分，否则只报告归一化色标位置。以同一组嵌套阈值切成四档，细档两两合并应逐像素还原上一档；端点归属、无效值和有效域预先固定。零号颜色档按有效材料计。先保留未做标签后处理的结果，再单列固定清理规则后的结果。各档独立清理可能改变边界，须报告合并回粗档后的不一致。原有 v4 逐档采色、剔除近白黑种子、去小块及可能回退的完整路径可以作为应用对照，记录实际保留的档数与执行分支。
- **几何与目视。** 精确共享边、固定参数平滑及回退沿用八图协议。逐档记录非空颜色档数、四连通块数、内部界面总长、短段与回退数。跟踪同一粗档阈值两侧的边，查看细分后共同保留的轮廓是否漂移或断开。界面长度按有效面积归一，并报告每千像素界面长度对应的短段、回退和建议补点数。掩膜内及紧邻修补边界的轮廓与其余区域分列。四档看同一窗口并以同一倍率展示，按可辨识过渡、遮挡或插值疑点、需要保形的折返逐处标记。
- **首轮产物。** P1 四档全图与固定局部、P0 遮挡同窗、逐档统计和标记坐标。区分“建议补点”与“实际编辑”。根据细分带来的可辨结构、碎片和人工代价给出该图的可用范围；若结论依赖遮挡或清理参数，则注明条件。

### 复跑当前实验

在仓库根目录执行。新运行写入独立目录。将清单中的运行 ID 指向复跑结果后，第二条命令按已审阅输入重建标注和总览。若图像或标签字节变化，需要重新审阅该图的标注。

```powershell
uv run --locked --isolated --with vtracer==1.0.0 --with resvg-py==0.5.0 python experiments/multiscene_boundary/run_denoised.py --run-id denoised_replay
uv run --locked --isolated python experiments/multiscene_boundary/summarize_suite.py --render
```

<details>
<summary>历史实验：原 JPG 叠图、旧标签与旧版补点标记（已撤回）</summary>

每张图从已有审阅 labels 建共享边图，一路保留精确像素边，一路用当前三次 P 样条平滑。两批共八张图，共用初始 λ=1、结点间距 8 px、位移约束 3 px、闭环面积容差 2%，沿用已有约束检查和回退。Fig. 5A 的 [v6 验收版](../junction_lens_20261119_v2/delivery_v6_final/report.html) 用于解释旧分区的尖端与会合点差异。本轮没有改动生产算法或默认参数。

## 旧八图的统计与标记（已撤回）

旧八图清单 已用修复后的 ph01 替换原漏分版。七张图通过现有校验。共 **211 条分区界面，188 条完成拟合，23 条回退**，其中 `newimage_p2` 全图回退占 14 条。检查的 **124 处内部网格接点有 4 处偏移，均为对角接触**。统计读取各图的实际运行结果并核对输入哈希和配置。 （历史读数）

| 人工处理 | 位置 | 理由 |
| --- | --- | --- |
| 优先补转折点或保留原短段 | [ph01 H2](runs/ph01_repair_02/ph01_page8_panel3/H2.png) **(63, 273)**、[Fig. 6 B1](runs/fixed_01/paper22_fig6/B1.png) **(207, 90)** | 两处转折在原图可见，平滑后到原角点的距离分别为 **3.45 px**、**1.85 px**。 |
| 保护薄层尖端 | [Fig. 5A A3](runs/fixed_01/paper22_fig5a/A3.png) **(341.5, 121)** | 沿用本轮 Fig. 5A 输入时，右尖附近优先保留原短段，或在上下边分别补保形点。截面厚度 **2.00 → 0.98 px**。 |
| 核实舌尖后决定补点 | [newimage_p0 C1](runs/extension_01/newimage_p0/C1.png) **(282, 81)** | 舌尖被磨圆 **2.42 px**，但原图是连续色带，先核对这个舌尖是否属于目标分区。 |
| 确认相接后再锁共享点 | [N1](runs/fixed_01/newimage_p1/N1.png)、[Q3](runs/fixed_01/paper23_fault_guided/Q3.png)、[J1](runs/extension_01/paper23_fig7a/J1.png)、[J2](runs/extension_01/paper23_fig7a/J2.png) | 四处对角接触偏移 **0.75、0.48、0.68、0.59 px**。在原图支持相接时，让相关边共享一个控制点。 |
| 先复核输入 | [C2](runs/extension_01/newimage_p0/C2.png)、[D1](runs/extension_01/newimage_p2/D1.png)、[D2](runs/extension_01/newimage_p2/D2.png)、[A1](runs/fixed_01/paper22_fig5a/A1.png)、[A2](runs/fixed_01/paper22_fig5a/A2.png)、[B3](runs/fixed_01/paper22_fig6/B3.png)、[H3](runs/ph01_repair_02/ph01_page8_panel3/H3.png) | 包括图框、深度刻度、文字、原分区接点位置。先确认分区与图幅，再决定曲线操作。 |

## ph01 矢量化补分

原八图测试中的 ph01 左右翼存在清楚的浅紫／灰紫换色，旧分区将它们都归为标签 2。用 VTracer 1.0 先矢量化数据域，裁掉左侧 28 px 深度轴，保留其余原图。默认颜色设置得到 114 条 SVG 路径，精细颜色设置得到 334 条，两组都能看到漏掉的换色，精细组还引入较多色差碎片。采用默认组的已审阅浅紫面 48、40、17，回填为标签 7。保留旧分区的蓝／紫外界，局部收掉 SVG 与旧边之间的窄缝。

只把旧标签 2 的 10,686 个像素改为标签 7，其中 10,452 个来自审阅通过的 SVG 面，234 个用于消除并行窄缝。新标签有三个四连通分量。左翼转折和右翼斜界在叠图中可见，分量没有跨中间竖线强接。下方棕／锈色的软过渡、旧竖线和标注区域保留原标签。修复版仍使用原裁图坐标和原标签矩阵尺寸。

用与八图测试相同的 P 样条配置复检，修复版有 71 条内部界面，62 条完成拟合、9 条回退，44 处内部接点均保留，现有校验无报错。旧版漏分位置 H1 和补回的右翼 H4 改作保留对照，底部 H2 和轴边 H3 仍需人工处理。 [旧版漏分对照](runs/extension_01/ph01_page8_panel3/review.png)

- [修前修后总图](runs/ph01_repair_02/repair_aligned/comparison.png) · [左翼](runs/ph01_repair_02/repair_aligned/left_contact.png) · [右翼](runs/ph01_repair_02/repair_aligned/right_contact.png)
- [修复 labels](runs/ph01_repair_02/repair_aligned/labels.npz) · [像素改动与接触统计](runs/ph01_repair_02/repair_aligned/metrics.json)
- [SVG 面编号图](runs/ph01_repair_02/default/face_review.png) · [默认版 SVG](runs/ph01_repair_02/default/trace.svg) · [归并记录](../svg_vectorization/ph01_face_review.json)
- [修复版人工标注](runs/ph01_repair_02/ph01_page8_panel3/review.png) · [同参数复检指标](runs/ph01_repair_02/ph01_page8_panel3/metrics.json) · [标记量测](runs/ph01_repair_02/ph01_page8_panel3/review_metrics.json)

复跑时为三步指定同一个新运行 ID：

```powershell
uv run --locked --isolated --with vtracer==1.0.0 --with resvg-py==0.5.0 python experiments/svg_vectorization/run_ph01_vector_repair.py --run-id ph01_repair_03
uv run --locked --isolated --with vtracer==1.0.0 --with resvg-py==0.5.0 python experiments/svg_vectorization/run_ph01_vector_repair.py --run-id ph01_repair_03 --review experiments/svg_vectorization/ph01_face_review.json
uv run --locked --isolated python experiments/multiscene_boundary/run_comparison.py --historical-input --run-id ph01_repair_03 --panel ph01_page8_panel3 --labels experiments/multiscene_boundary/runs/ph01_repair_03/repair_aligned/labels.npz
uv run --locked --isolated python experiments/multiscene_boundary/run_comparison.py --historical-input --run-id ph01_repair_03 --panel ph01_page8_panel3 --marks experiments/multiscene_boundary/ph01_repaired_review_points.json
```

## 新增四图结果

| 算例 | 分区界面数 | 有曲线离开原接点 | 发现 |
| --- | ---: | ---: | --- |
| [newimage_p0](runs/extension_01/newimage_p0/review.png) | 7 | 0/4 | 小口袋两端保持原位。深蓝舌尖被磨圆，所选原角点到样条为 2.42 px。小口袋与黑十字重叠，其材料归属还需复核。 |
| [newimage_p2](runs/extension_01/newimage_p2/review.png) | 14 | 0/6（全图回退） | 第 7 段原轨迹反复经过图框附近 11 个棋盘格式接触点。14 条界面均原样返回，回退后校验仍报该段自交。本例记录为验证失败。 |
| [ph01 Page 8 Panel 3 · 修复版](runs/ph01_repair_02/ph01_page8_panel3/review.png) | 71 | 0/44 | 左右翼漏线已补回，62 条完成拟合，8 条短段和 1 个轴数字附近闭环回退。底部薄层台阶的原角点到样条仍为 3.45 px。 |
| [paper23 Fig. 7A](runs/extension_01/paper23_fig7a/review.png) | 43 | 2/25 | F2、F3 下端接点保持原位。F1 附近和 F2 上方点线附近，两个对角接触分别离开原格点 0.68 和 0.59 px。 |

两份 paper23 断层图来自同一原图的不同裁图和分区版本，结果按两个处理场景计算。

ph01 的 3.45 px 是原角点到拟合边的距离。当前 3 px 约束检查的方向是拟合采样点到最近原边顶点。原尖角被磨掉时，这两个方向可以给出不同结果。ph01 在这里用作已知漏分的压力测试，没有用于调参。

### 新增人工标记

| 标记 | 坐标 (x, y) | 建议 |
| --- | --- | --- |
| [C1](runs/extension_01/newimage_p0/C1.png) · [C2](runs/extension_01/newimage_p0/C2.png) | (282, 81) · (217, 105) | 核实舌尖后保留短段或补保形点。小口袋先复核黑十字遮挡。 |
| [D1](runs/extension_01/newimage_p2/D1.png) · [D2](runs/extension_01/newimage_p2/D2.png) | (429, 3) · (493, 83) | 先核对图框数据域和棋盘格接触。黑十字旁的原轮廓另行复核。 |
| [H1](runs/ph01_repair_02/ph01_page8_panel3/H1.png) · [H2](runs/ph01_repair_02/ph01_page8_panel3/H2.png) · [H3](runs/ph01_repair_02/ph01_page8_panel3/H3.png) · [H4](runs/ph01_repair_02/ph01_page8_panel3/H4.png) | (86, 146) · (63, 273) · (10, 25) · (219, 141) | H1、H4 为已补回的两侧界面。H2 底部台阶补转折点或保留短段。H3 左框闭环先核对裁图。 |
| [J1](runs/extension_01/paper23_fig7a/J1.png) · [J2](runs/extension_01/paper23_fig7a/J2.png) | (669, 209) · (336, 186) | 两处对角接触先确认物理连接，再决定是否锁同一个控制点。 |

[第二批原始标记](extension_review_points.json) 包含 F2、F3 的两个保留对照，当前 ph01 使用[修复版标记](ph01_repaired_review_points.json)。量测分别见 [newimage_p0](runs/extension_01/newimage_p0/review_metrics.json)、[newimage_p2](runs/extension_01/newimage_p2/review_metrics.json)、[ph01 修复版](runs/ph01_repair_02/ph01_page8_panel3/review_metrics.json) 和 [paper23 Fig. 7A](runs/extension_01/paper23_fig7a/review_metrics.json)。[newimage_p2 校验记录](runs/extension_01/newimage_p2/metrics.json) 保留了回退后的错误。

## 首批四图结果

| 算例 | 分区界面数 | 有曲线离开原接点 | 发现 |
| --- | ---: | ---: | --- |
| [newimage_p1](runs/fixed_01/newimage_p1/review.png) | 12 | 1/7 | 顶部色带的对角接触处，3/4 边离开原接触点 0.75 px。相邻的普通三支接点保持原位。 |
| [Fig. 5A](runs/fixed_01/paper22_fig5a/review.png) | 15 | 0/7 | 透镜两端的接点保持原位，尖端邻近截面仍变薄。左侧 1.00→0.51 px，右侧 2.00→0.98 px，主体示例截面 17.00→16.47 px。旧分区和 v6 的尖端差异也保留了下来。 |
| [Fig. 6](runs/fixed_01/paper22_fig6/review.png) | 12 | 0/6 | 中部黑线转虚线处的尖角被磨圆，精确角点到样条约 1.85 px。旁边的三支共享接点保持原位。 |
| [paper23_fault_guided](runs/fixed_01/paper23_fault_guided/review.png) | 37 | 1/25 | F2 和 F3 下端的已分区接点保持原位。F3 斜支上端附近的对角接触，6/11 边离开原点 0.48 px。 |

76 条界面均通过现有校验。45 处内部网格接点中，43 处仍被所有相接曲线穿过，另两处是对角接触。这里的接点来自相邻 2×2 像素内出现至少三种标签，含标签 0 的背景交汇。距离用原接点到各相关拟合折线的最近距离。两处离开原点说明当前相交检查不能保证点接触留在原位。断层结论限于图上可见描线和已有分区曲线，本轮未估计实际断层错距。

### 首批人工补点与复核

每张图左上为原图，右上为精确边界，左下为平滑后边界，右下叠加两路结果。黄线是精确边界，青线是平滑。红圈为建议补点或锁点，紫圈为先复核输入，绿圈为保留对照。Fig. 5A 紫色十字是 v6 参考点。坐标使用裁图像素边网格，左上为原点。

| 标记 | 坐标 (x, y) | 建议 |
| --- | --- | --- |
| [N1](runs/fixed_01/newimage_p1/N1.png) | (305, 9) | 顶部色带。如果确认对角接触应该保留，让两条边共用一个点，或保留原短段。 |
| [A1](runs/fixed_01/paper22_fig5a/A1.png) · [A2](runs/fixed_01/paper22_fig5a/A2.png) | (215, 124) · (325, 118) | 两路都继承了旧的左尖和右端提前会合位置。恢复时参考 v6，联动相邻曲线。 |
| [A3](runs/fixed_01/paper22_fig5a/A3.png) | (341.5, 121) | 旧分区的右尖附近被压薄。优先保留原短段，或在截面两侧边分别补保形点。 |
| [B1](runs/fixed_01/paper22_fig6/B1.png) | (207, 90) | 在实线与向下虚线接合处补一个转折控制点，或保留该短段原边。 |
| [B3](runs/fixed_01/paper22_fig6/B3.png) | (261, 139) | 已分区边界在白字和红箭头旁起伏。先判断输入边界是否合理，再选点。 |
| [Q3](runs/fixed_01/paper23_fault_guided/Q3.png) | (1720, 286) | 原图支持该接触时补共享控制点。虚线处位置有歧义，保留人工判断。 |

[全部标记与理由](review_points.json) 包含四处保留对照。每个样本的 `metrics.json` 记录输入哈希、配置、所有内部接点和校验结果，`review_metrics.json` 记录标记点量测与 Fig. 5A 的薄层截面。

- [色层图量测](runs/fixed_01/newimage_p1/review_metrics.json)
- [Fig. 5A 量测](runs/fixed_01/paper22_fig5a/review_metrics.json)
- [Fig. 6 量测](runs/fixed_01/paper22_fig6/review_metrics.json)
- [断层图量测](runs/fixed_01/paper23_fault_guided/review_metrics.json)

## 复跑

```powershell
uv run --locked --isolated python experiments/multiscene_boundary/run_comparison.py --historical-input --run-id fixed_02
uv run --locked --isolated python experiments/multiscene_boundary/run_comparison.py --historical-input --run-id fixed_02 --marks experiments/multiscene_boundary/review_points.json
```

两条命令使用相同的运行 ID。可用 `--panel` 单独执行某张图。断层图的全图相交检查比其他样本耗时更长。标注只生成审阅图和量测，原分区及其控制点未修改。

第二批原输入的复跑命令如下，其中旧 ph01 供历史对照。旧八图当时使用上文单独复跑的 ph01 修复版：

```powershell
uv run --locked --isolated python experiments/multiscene_boundary/run_comparison.py --historical-input --suite extension --run-id extension_02
uv run --locked --isolated python experiments/multiscene_boundary/run_comparison.py --historical-input --suite extension --run-id extension_02 --marks experiments/multiscene_boundary/extension_review_points.json
```

</details>
