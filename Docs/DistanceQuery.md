# 距离查询的计算范围

## 查询路径

1. [加载器](../Source/App/BrepLoader.cpp) 读取每个面的 NURBS 数据、UV 三角形、顶点、OBB 和二阶导数界。
   [ModelBvh](../Source/Distance/ModelBvh.cu) 对所有三角形属性采用同一排列。
2. [候选阶段](../Source/Distance/LocalDistanceQuery.cu) 遍历两棵 BVH，利用包围盒和局部
   Frank–Wolfe 优化得到候选点对。交给定界阶段的数据包含完整的叶节点对覆盖和逐槽 OBB 下界。
   仅保留优化器访问过的片对可能遗漏最小值。
3. [定界阶段](../Source/Distance/GlobalDistanceQuery.cu) 在曲面上重新求值候选点，
   用可行点对确定距离上界并统计初始片对。
   [全局搜索](../Source/Distance/GlobalDistanceSearch.cu) 利用[曲面片对距离界](../Source/Distance/PatchPairDistanceBounds.cu)
   和[自适应细分](../Source/Distance/PatchPairRefinement.cu) 缩小区间。
   GPU 队列、待生成的分页和主机暂存任务都参与下界计算。候选阶段发生容量溢出时，定界阶段重新枚举完整覆盖。

调用 [DistanceQueryApp::run](../Source/App/DistanceQuery.cpp) 即可完成查询。两个阶段共用 BVH 排序，
候选阶段部分距离量使用平方单位，最终的 `lowerBound`、`upperBound` 和 `distanceTolerance`
均使用模型长度单位。容差由相对容差和两个根包围盒中较大的对角线长度确定。
同一应用实例可串行复用，不支持并发查询。

## 候选交接与分页

应用将三角形数较少的模型放在 A 侧。遍历先同时展开两棵树，较浅的树到达叶节点后，
只继续展开另一棵。建树、局部优化和定界共用 [bvhTriangleRange](../Source/Distance/ModelBvh.cuh)。
当三角形数为奇数时，左子树多分一个三角形。

每个叶节点含一到两个三角形。第 `i` 个叶节点对的 OBB 距离平方存放在
`4*i + offsetA + 2*offsetB`，两个偏移量分别表示三角形在叶节点内的位置。
无效槽填 `-1`。定界阶段直接读取候选工作区中的节点数组和下界，直到本次查询返回。

若候选阶段成功返回空集合，所有片对都已剪枝。若候选生成期间发生容量溢出或显存分配失败，
定界阶段从完整模型重新枚举。两条枚举路径都在首次计数时固定上界并计算前缀和。
分页重放沿用该上界，避免更优点对改变已有页码对应的片对。

## 裁剪误差示例

设面映射为 $S$，原始裁剪域为 $D$，保存的 UV 三角形并集为 $K$。
查询在 $S(K)$ 上求距。即使曲面求值精确，$K$ 与 $D$ 的差异仍可能改变最小距离。
区间成立还依赖输入包围盒与导数界的保守性，以及数值计算的精度。

[回归用例 `checkTrimChordError`](../Test/GeometryMigration.cu) 使用两个共面的平面片。
以下坐标均为映射后的平面坐标。

- 第一片的存储三角形顶点为 $(0,0)$、$(2,0)$、$(1,1)$，最高点的纵坐标为 $1$。
- 第二片覆盖矩形 $[0,2]\times[3,5]$。两片相距 $3-1=2$。
- 假设第一片从 $(0,0)$ 到 $(1,1)$ 的真实边界为
  $c(t)=(t,4t-3t^2)$，$0\le t\le1$。曲线在 $t=2/3$ 处达到最高点 $y=4/3$，
  因而真实距离为 $3-4/3=5/3$。

此时搜索区间可以收敛到 $[2,2]$，裁剪误差仍为 $1/3$。
仅减小求解容差或继续细分存储三角形无法恢复被弦替代的曲线。

在 Windows Release 预设构建后运行以下命令。测试生成两份 IBrep2 输入并检查解析距离与求解结果的差异。

```powershell
$build = ".\out\build\windows-vs-release"
ctest --test-dir $build -R "^GeometryMigration$" --output-on-failure
$sample = "$build\Test\fixtures\GeometryMigration"
& "$build\CadDist.exe" "$sample\chord.ibrep2" "$sample\target.ibrep2"
```

## 未来接入真实裁剪域

要给出原始面的距离保证，需要从上游保留裁剪曲线、参数范围、环方向及孔洞归属，
或者提供经过验证的域近似误差界。若两个模型的真实集合与近似集合之间的双向
Hausdorff 距离上界分别为 $e_A,e_B$，由三角不等式，近似距离区间 $[L,U]$
可扩展为

$$
[\max(0,L-e_A-e_B),\ U+e_A+e_B].
$$

这只约束距离。若还要返回原始面上的点对，必须额外验证参数位于真实裁剪域内。
当前 IBrep2 文件未提供这些误差界，程序没有把它们假定为零。
