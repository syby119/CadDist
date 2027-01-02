# CadDist

CadDist 在 GPU 上计算两个 IBrep2 模型的曲面最小距离，返回距离上下界、曲面点对和停止状态。
代码基于 gCadDist 的提交 `3907525`，使用本仓库的 `Base/Gpu` 和 [GGM 0.7.0](Vendor/GGM)。

**误差范围**　当前区间针对 IBrep2 保存的 UV 三角形在 NURBS 曲面上的像。
文件没有原始裁剪环或参数曲线，`Converged` 仅表示在这个离散参数域上达到容差。
见[裁剪误差示例](Docs/DistanceQuery.md#裁剪误差示例)。

## 构建与运行

构建需要 CMake 3.25 及以上版本、C++20 编译器和支持 CUDA C++20 的 NVIDIA CUDA Toolkit。
运行查询需要兼容的 NVIDIA GPU。首次检出后，在仓库根目录初始化 GGM 和 CCCL 子模块。

```shell
git submodule update --init -- Vendor/GGM Vendor/CCCL
```

在 Visual Studio 2022 的 x64 开发者 PowerShell 中使用 Ninja 预设。

```powershell
cmake --preset windows-vs-release
cmake --build --preset windows-vs-release --parallel 4
ctest --test-dir out/build/windows-vs-release --output-on-failure
.\out\build\windows-vs-release\CadDist.exe
.\out\build\windows-vs-release\CadDist.exe Assets/spin1.ibrep2 Assets/spin2.ibrep2
```

Linux 或 WSL2 可使用 `linux-gcc-release` 预设。Visual Studio 多配置生成器也可直接使用
`cmake -S . -B build -G "Visual Studio 17 2022" -A x64` 和
`cmake --build build --config Release`。

默认使用单精度、CUDA 架构 `86`。在配置时可用 `-DCADDIST_USE_DOUBLE=ON` 切换到双精度，
用 `-DCMAKE_CUDA_ARCHITECTURES=native` 为本机 GPU 编译。
读取 IBrep2 时，GGM 在 CPU 上构造 NURBS 曲面并生成幂基系数，再通过 `toDevice()` 上传。
控制点和节点的标量类型 `NurbsSurface::Scalar` 与幂基系数的标量类型 `NurbsSurface::CScalar`
都跟随 `CADDIST_USE_DOUBLE`。局部优化使用幂基缓存，计算距离上下界时直接对原始齐次控制点做 de Boor 求值。

## 查询

`CadDist [<a.ibrep2> <b.ibrep2>]` 无参数时使用仓库内的两个 spin 示例。
退出码 `0` 表示收敛，`1` 表示参数、输入、数值或运行错误，`2` 表示达到预算或精度限制。
遇到限制时应检查剩余区间。查询使用的三角形顺序由 BVH 决定，点对顺序可能与文件顺序不同。

C++ 目标链接 `CadDist::Core`，通过 [DistanceQueryApp](Include/App/DistanceQuery.h) 复用模型和工作区。

```cpp
#include "App/DistanceQuery.h"

DistanceQueryApp app("a.ibrep2", "b.ibrep2");
Options options;
options.relativeTolerance = Scalar(1e-6);
auto result = app.run(options);
```

## 读取 CadUntrim 三角分解

链接 `CadDist::Core` 后，可用 [loadCadUntrimModel](Include/App/CadUntrimLoader.h) 读取
[CadUntrim 导出的 CADUTPCH v1 文件](https://github.com/syby119/CadUntrim/blob/16bacb8993bfb615f25d0c8e6091f83596988043/Docs/PatchFile.md)。
读取在 CPU 上完成，无需 OCCT 或原始 BREP。文件中的几何和系数始终保留双精度。

```cpp
#include "App/CadUntrimLoader.h"

auto model = loadCadUntrimModel("model.cadut");
auto triangleCount = model.cPatches.size() + model.hPatches.size() + model.tPatches.size();
```

[CadUntrimModel](Include/App/CadUntrimModel.h) 在 CPU 上保留文件记录，包括边界曲线、有向参数区间和 Bernstein 系数。
每个三角片的 `face` 索引指向 `model.faces`，面的 `surface` 索引指向 `model.geometry`。
多个面可共享同一支撑曲面，各自保留按行存储的 3×4 放置矩阵 `placement`。
含 Q 或 R 四边形的文件会抛出异常，以免漏读部分模型。

## 在 GPU 上计算三角片的 UV

三种计算类型位于全局命名空间，可单独包含各自的头文件。给定参考三角形上的
`s ≥ 0, t ≥ 0, s+t ≤ 1`，`patch.uv(s, t)` 返回 `double2`。这一步始终使用双精度，
避免相邻的 UV 端点在单精度下重合。

GPU 上的三角片统一按正向参数求值。交换 `s,t` 不改变三角片覆盖的区域，因此距离计算无需保存朝向。
CPU 文件记录保留 `reversed`。如需按 CadUntrim 的原始朝向复现某个采样点，
当该标记为真时调用 `patch.uv(t, s)`。

| 类型 | UV 域中的边界 | 正向映射 |
| --- | --- | --- |
| [CPatch](Include/Geometry/CPatch.h) | 两条曲边和一条直边 | Bernstein 映射，`x=s+t, y=t` |
| [HPatch](Include/Geometry/HPatch.h) | 一条曲边和两条直边 | Bernstein 映射，`x=t, y=s` |
| [TPatch](Include/Geometry/TPatch.h) | 三条直边 | `(1-s-t)P + sA + tB` |

[GpuPatches](Include/App/GpuPatches.h) 将三类计算数据分别上传到设备。C、H 的
[Bernstein 映射](Include/Geometry/BernsteinMap.h) 直接引用同一块显存中的各自系数段。
上传时会按面创建 GGM 曲面，并将放置矩阵应用于局部坐标系或控制点。
CadUntrim 的曲面和 B 样条幂基系数始终使用双精度，不受 `CADDIST_USE_DOUBLE` 影响。
同一面的三角片共享一个设备曲面。上传后可释放 CPU 记录，所有使用指针的内核完成前须保留 `GpuPatches` 实例。

```cuda
#include "App/GpuPatches.h"

template <class Patch>
__global__ void sampleUV(Patch const* patches, size_t count, double2* result) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        result[i] = patches[i].uv(0.25, 0.5);
    }
}

void sampleCurvedPatches(CadUntrimModel const& model) {
    GpuPatches gpu(model);
    auto const& patches = gpu.cPatches(); // 也可使用 hPatches() 或 tPatches()
    if (!patches.empty()) {
        gpu::Buffer<double2> result(patches.size());
        sampleUV<<<divUp(patches.size(), 128), 128>>>(patches.data(), patches.size(), result.data());
        CHECK_CUDA(cudaDeviceSynchronize());
    }
}
```

### 从 Patch 取得曲面

三种 Patch 直接存储 `uint64_t surface`。高 4 位是 `ggm::SurfaceType`，低 60 位是设备地址。
[PatchCommon.h](Include/Geometry/PatchCommon.h) 提供 CPU 和 GPU 共用的编解码函数。
`packSurface(ptr)` 从具体曲面类的静态成员 `type` 取得类型。设备地址的高 4 位必须为零，编码时不做范围检查。
`ggm::SurfaceType::Plane` 的值为零，因此不能用类型值判断指针是否为空。
`surfacePointer(surface)` 返回 `void const*`。已知类型时可在内核中直接取出对应指针。

```cuda
// 需要包含 <GGM/Surface/Plane.h>
using Plane = ggm::TPlane<double3>;
if (surfaceType(patch.surface) == Plane::type) {
    auto plane = surfacePointer<Plane>(patch.surface);
    auto uv = patch.uv(s, t);
    auto point = plane->getPoint(uv.x, uv.y);
}
```

返回的点已在模型坐标系中。GGM 和 CadUntrim 的圆锥面都沿母线度量 `v`，可直接使用原始参数。
周期 B 样条按一个完整周期展开，跨周期求值时需将参数折回该周期。
当前 `DistanceQueryApp` 仍以 IBrep2 为输入。

## 工具

| 目标 | 用途 |
| --- | --- |
| `extendIBrep` | 将 `.ibrep` 转成包含二阶导数界的 `.ibrep2`，或用 `--recompute-bounds` 重算导数界 |
| `splitIBrepKnots` | 沿节点线细分现有 UV 三角形并更新导数界 |
| `validateIBrep2` | 抽样检查导数界并写出 JSON 报告 |
| `fillIBrepOBBs` | 采样拟合 OBB，需要 Eigen3 和 `-DCADDIST_BUILD_OBB_TOOL=ON` |
| `benchmark` | 重复查询并报告距离区间、点对验证、队列用量和计时 |

Ninja 构建将工具放在对应构建目录的 `Tools/` 下。示例命令使用独立的输出路径。

```powershell
$tools = ".\out\build\windows-vs-release\Tools"
& "$tools\extendIBrep.exe" Assets/spin1.ibrep out/spin1.ibrep2
& "$tools\validateIBrep2.exe" out/spin1.ibrep2 out/spin1-check.json
& "$tools\benchmark.exe" Assets/spin1.ibrep2 Assets/spin2.ibrep2 5
```

命令行查询只使用 `Base/Gpu` 的 CUDA 资源封装。窗口与图形模块 `Base/Common`、
`Base/Graphics` 及 CUDA–OpenGL 互操作仍独立维护，构建查询程序无需 GLFW、GLAD 或 GLM。

## 开发

仓库使用 pre-commit 和 clang-format 检查空白字符、文件末尾换行及 C++ 代码风格。
安装这两个工具后，在仓库根目录运行以下命令。本地验证使用了 clang-format 23。

```shell
pre-commit install
pre-commit run --all-files
```
