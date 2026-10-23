# 分区边界“段”的定义：计算几何 / CV 调研

> 2026-10-23。问题：给定 label 分区，如何把边界定义成由两侧区域决定的曲线段；
> 多区域交汇处暂时不强行拆解。本文只做调研与设计，不实施。

## 0. 结论

你的定义是对的：**边界段的主键应该是它分隔的两块区域 (a, b)，而不是几何上切出来的 junction 小段。**

但比“像素中心点的边界 + skeleton”更合适的表示是：

> **把图像看成二维胞腔复形（cell complex）：像素是 2-cell，像素之间的“裂缝”是 1-cell，网格角点是 0-cell；边界就是两侧 label 不同的裂纹（crack）集合。**

这样：

- 每条裂纹天然有左、右两个区域；
- 边界段 = 同一无序区域对 (a, b) 的裂纹连通分量；
- 多区域交汇处是一个 0-cell 顶点，不需要把段切开；
- 外矩形边界 = 区域与虚拟 outside 之间的裂纹；
- 不需要 skeleton，也不存在“2 px 边界带该取哪一侧”的歧义。

这比我此前用像素中心点 + skeleton 的 graph 更接近你想要的“由两侧区域定义”。

---

## 1. 为什么像素中心点 + skeleton 不够

当前 `boundary_union` 标记的是**像素质心**：

    B(L) = { x | 存在 y ~ x，L(y) ≠ L(x) }

它适合可视化，但用来定义曲线段有三个问题：

1. 一个 transition 会同时落在两侧像素上，形成 2 px 带；
2. 2 px 带 skeleton 不是唯一的，junction 处会产生大量短 branch；
3. 一旦 skeleton 在 branch 处被拆开，段的主键就变成了“几何小段”，而不是区域对 (a, b)。

这正是此前出现“376 条路径、186 条短路径”以及 ph01 一条 pair boundary 被拆成 62 段的原因。问题不在平滑器，而在边界表示。

---

## 2. 数字拓扑中的 crack / inter-pixel 表示

### 2.1 三类 cell

二维图像可以看成：

- **2-cell**：一个像素；
- **1-cell**：两个 4 邻接像素之间的裂缝（crack / linel）；
- **0-cell**：四个像素共享的网格角点。

边界不放在像素中心，而放在像素之间。对于相邻像素 p、q：

    如果 L(p) ≠ L(q)，则它们之间的 crack 属于边界。

每条 crack 两侧恰好各有一个像素，因此有两个 label；如果一侧是图像外部，就记作 `OUTSIDE`。

这正好符合“边界段由其两侧的区域定义”。

### 2.2 边界段

对无序区域对 (a, b)，取所有两侧为 a、b 的 crack。这个集合的每个连通分量就是一个边界段：

    segment key = (min(a,b), max(a,b), component_index)

段在裂纹图的 0-cell（网格角点）处结束或相交。多区域交汇只是一个顶点，不需要把同一 pair 的段在那里强行拆开。

### 2.3 外矩形

把图像外部视为虚拟区域 `OUTSIDE`。图像四条边上的 crack 分隔 `label` 与 `OUTSIDE`，因此外矩形边界自动出现：

- 内部界面：pair (a, b)；
- 外矩形：pair (a, OUTSIDE)；
- 不需要再单独补一条矩形。

这比“先取内部边界，再手工加外框”更统一。

### 2.4 对角线歧义

在 2×2 的四个像素中，可能出现 checkerboard 式的对角接触。此时裂纹图的顶点上有多个裂缝相遇，面（区域）如何绕顶点连接需要约定。

标准处理是 **well-composed images**：排除这种对角歧义，使边界成为 1-manifold。若不做 well-composed 化，就必须明确一个顶点规则（例如对角同 label 是否连通）。这个决定会影响多区域交汇，但不会影响“段按区域对定义”的原则。

---

## 3. 计算几何：planar map / DCEL

有了 crack 图，接下来是平面图/平面剖分。

### 3.1 DCEL / half-edge

Doubly-Connected Edge List（DCEL）适合表示：

- 顶点：网格角点或多区域交汇点；
- 半边：每条 crack 分成两条有向半边；
- `twin`：左右两个方向；
- `face`：区域（包括 outside）；
- `next/prev`：绕 face 的边界环；
- 每个 face 可以有 outer boundary 和若干 inner boundaries（孔洞）。

每条半边可以带：

    left_label, right_label

这就是 pair-defined segment 的直接来源。多区域顶点只是多条 half-edge 的交点，不需要把一条 pair 边界拆成“junction 小段”。

### 3.2 与 RAG 的关系

Region Adjacency Graph（RAG）是它的对偶：

- 每个区域是 RAG 的节点；
- 每条相邻边界弧是 RAG 的边；
- 边可以带 shared boundary length、boundary strength。

RAG 适合做合并/层次化，但不提供几何曲线。DCEL 提供几何 + 拓扑；RAG 可以作为 DCEL faces 的摘要。

### 3.3 孔洞和外部

DCEL 的 face 可以有多个 boundary cycles：

- 外部边界环；
- 内部孔洞环；
- 外矩形就是 outside face 与各区域 face 的公共边界。

“每个区域单连通”不能靠外框自动保证：环状区域仍有内边界；要单连通，必须显式填孔或拆成简单区域。

---

## 4. 轮廓追踪和 iso-contour 的经验

### 4.1 逐 label 的 border following

Suzuki–Abe 的 border following 是经典方法，但它对每个二值区域追踪外边界/孔边界。对于多 label 分区：

- 两个区域共享的边界会被追踪两次；
- 需要事后按 label pair 去重；
- 在交汇处容易出现重复或归属歧义。

它适合二值对象轮廓，不适合作为“共享边界段”的唯一来源。

### 4.2 Marching Squares

Marching Squares 对单区域或单 iso-value 很好，但多 label 图像没有单一 iso-value：

- 区域 A 同时接触 B、C 时，A/B 和 A/C 需要不同阈值；
- 逐 label 提取会重复共享边界；
- saddle case 本身有连接歧义。

因此它更适合边界可视化或单区域轮廓，不是 pair-defined 边界网络的首选。

### 4.3 结论

crack-edge graph 比 skeleton、逐 label contour、marching squares 更直接地满足“段由两侧区域定义”。

---

## 5. CV 方面能借什么

### 5.1 边界强度 / 方向

- gPb / Oriented Watershed Transform（Arbeláez et al. 2011）把边界强度和方向用于 watershed arcs 与 RAG。
- 这可以用于：
  - 判断一条 crack 段是否可靠；
  - 给 merge/review 提供置信度；
  - 处理标签边界与图像边缘不一致的情况。
- 但它不能替代 label pair 定义；它只是在已有段上提供弱证据。

### 5.2 边缘连接和 junction

- Tensor voting（Medioni/Lee）可以从零散边缘点推断曲线、端点和 junction；对遮挡/缺口后的 contour completion 有价值。
- 这适合：
  - 标签在文字/遮挡处断开时，提出补线候选；
  - junction 类型判断；
  - 但仍应回到 label pair 和人工 review，不能自动重分割。

### 5.3 主动轮廓 / 水平集

- Geodesic active contours 可以贴近图像边缘，但会重新解释边界，不能保证 label pair 拓扑。
- 更适合 Layer 2 的“在已有段内微调”，不适合定义段。

### 5.4 结论

CV 方法适合提供边界强度、缺口补全和 junction 置信度；**段的存在与身份仍应由 label pair 决定**。

---

## 6. 推荐的数据模型

### 6.1 CrackBoundaryGraph

建议把当前像素中心点的 `BoundaryGraph` 替换/降级为可视化工具，新增：

    CrackVertex: 网格角点 (i, j)
    CrackEdge: 相邻像素之间的一条裂缝
        left_label: int | OUTSIDE
        right_label: int | OUTSIDE
    BoundarySegment:
        pair: (min(a,b), max(a,b))
        component: int
        edges: ordered crack chain
        closed: bool
        start_vertex / end_vertex
        action: keep/review/remove

段的主键：

    (pair, component)

而不是“第几条 skeleton 路径”。

### 6.2 构建步骤

1. 给 labels 外围补 `OUTSIDE`；
2. 对所有 4 邻接像素对，若 label 不同，生成一条 crack；
3. 每条 crack 记录 left/right label；
4. 按无序 pair 分组；
5. 在 crack 图的 0-cell 上求连通分量；
6. 每个分量按 half-edge 顺序排成链；闭合则 `closed=True`；
7. 多区域顶点只作为段端点/交点，不在此处拆分 pair 段；
8. 生成 DCEL faces + RAG；
9. 校验 Euler 公式、face 数、孔洞、外边界。

### 6.3 外矩形

不需要额外补线：

- 图像边界的 crack 已经分隔 label 与 `OUTSIDE`；
- 外矩形是这些 crack 的并集；
- `OUTSIDE` 是 DCEL 的外 face。

### 6.4 与平滑层的接口

- 每条 `BoundarySegment` 的 crack 中点序列就是拟合初始折线；
- 端点落在 0-cell（交汇点或边界角点），固定；
- `pair=(a,OUTSIDE)` 的段是 domain edge，保持直线；
- `pair=(a,b)` 的内部段可送入 P-spline；
- 多区域交汇只共享端点，不跨段拟合；
- 孔洞是闭合段。

### 6.5 异常处理

- pair 分量出现 degree > 2 的内部顶点：标记 review，不自动拆；
- 对角歧义：well-composed 化或固定顶点规则；
- 缺口/文字遮挡：crack 段自然断开；先 review，不自动补；
- 小碎片：在 labels 上清理后重建 crack 图，不在 crack 图上删边。

---

## 7. 与当前代码的关系

当前已有：

- `boundary_union` / `closed_boundary_union`：像素质心并集，保留作可视化/审计层；
- `partition.prune_small_components`：label 清理；
- `crack_boundary.py`：本报告推荐的 canonical 段层。它直接在像素间的 crack 上建图，按 label pair + 连通分量定义 `BoundarySegment`，并从虚拟 `OUTSIDE` 自动得到外矩形；
- 旧的 pixel-skeleton graph 原型已移除，不再作为段定义。

当前实现的选择：

1. `boundary_union` 继续用于审计/显示；
2. `CrackBoundaryGraph` 是 canonical 段层；
3. 外矩形是 `(label, OUTSIDE)` 的 crack 段；
4. 平滑层只读 `BoundarySegment`，不读 skeleton 路径；
5. 多区域交汇只作为顶点；同一 pair 的段不被 junction 强行拆开。

---

## 8. 验证清单

- 每条 crack 两侧 label 完备，且至少一侧非 OUTSIDE；
- 外矩形 crack 覆盖四条边；
- 每个 pair/component 的段链连续，闭合段首尾相接；
- 段端点只落在顶点/外边界；
- Euler 公式/face 数/孔洞数与 labels 一致；
- 区域邻接关系与 RAG 一致；
- 不产生 skeleton spur；
- 同一 pair 的多个分量保持分开；
- 小碎片清理后重新建图，段 ID 可复现。

---

## 9. 参考文献

1. Kovalevsky, V. A. (1989). Finite topology as applied to image analysis. *Computer Vision, Graphics, and Image Processing*, 46(2), 141–161. https://doi.org/10.1016/0734-189X(89)90139-4
2. Rosenfeld, A. (1979). Digital topology. *The American Mathematical Monthly*, 86(8), 621–630. https://doi.org/10.1080/00029890.1979.11994873
3. Kong, T. Y., & Rosenfeld, A. (1989). Digital topology: Introduction and survey. *Computer Vision, Graphics, and Image Processing*, 48(3), 357–393. https://doi.org/10.1016/0734-189X(89)90127-8
4. Latecki, L. J., Eckhardt, U., & Rosenfeld, A. (1995). Well-composed sets. *Computer Vision and Image Understanding*, 61(1), 70–83. https://doi.org/10.1006/cviu.1995.1006
5. Damiand, G., Bertrand, Y., & Fiorio, C. (2004). Topological model for two-dimensional image representation: definition and optimal extraction algorithm. *Computer Vision and Image Understanding*, 93(2), 111–154. https://doi.org/10.1016/j.cviu.2003.09.001
6. Suzuki, S., & Abe, K. (1985). Topological structural analysis of digitized binary images by border following. *Computer Vision, Graphics, and Image Processing*, 30(1), 32–46. https://doi.org/10.1016/0734-189X(85)90136-7
7. de Berg, M., Cheong, O., van Kreveld, M., & Overmars, M. (2008). *Computational Geometry: Algorithms and Applications* (3rd ed.). Springer. (DCEL / planar subdivision)
8. Lorensen, W. E., & Cline, H. E. (1987). Marching cubes: A high resolution 3D surface construction algorithm. *ACM SIGGRAPH Computer Graphics*, 21(4), 163–169. https://doi.org/10.1145/37401.37422
9. Arbeláez, P., Maire, M., Fowlkes, C., & Malik, J. (2011). Contour detection and hierarchical image segmentation. *IEEE TPAMI*, 33(5), 898–916. https://doi.org/10.1109/TPAMI.2010.161
10. Lee, M.-S., & Medioni, G. (1999). Grouping -, →, and into regions, curves, and junctions. *Computer Vision and Image Understanding*, 76(3), 231–247. https://doi.org/10.1006/cviu.1999.0787
11. Freixenet, J., Muñoz, X., Raba, D., Martí, J., & Cufí, X. (2002). Yet another survey on image segmentation: Region and boundary information integration. *ECCV 2002*, LNCS 2352. https://doi.org/10.1007/3-540-47977-5_27

---

## 10. 一句话总结

**段应该由区域对定义；最自然的实现不是 skeleton，而是像素之间的 crack-edge 图。**
Junction 只是图的顶点，不是段的分割器；外矩形是 label 与 OUTSIDE 的 crack；多区域交汇可以先保留为顶点，不强行拆。
