# CadDist

CadDist 使用 C++20 和 CUDA C++20。当前可执行目标只编译 `Source/Main.cpp`，
运行后输出 `CadDist`。

## 构建与运行

构建需要 CMake 3.25 或更高版本、支持 C++20 的编译器和 NVIDIA CUDA Toolkit。
在 Windows 上使用 Visual Studio 2022 时，在仓库根目录运行以下命令。

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel
.\build\Release\CadDist.exe
```

## 基础模块

- `Base/Common` 提供应用循环、窗口、输入、事件和计时工具。
- `Base/Graphics` 封装 OpenGL 上下文、着色器、缓冲区、纹理和帧缓冲。
- `Base/Gpu` 封装 CUDA 内存、流、事件、纹理和 OpenGL 资源映射。

这些模块尚未加入可执行目标。编译全部模块还需要 GLFW、GLAD 和 GLM，
并将 `Base` 加入头文件搜索路径。

## 开发

仓库使用 pre-commit 和 clang-format 检查空白字符、文件末尾换行及 C++ 代码风格。
安装这两个工具后，在仓库根目录运行以下命令。本地验证使用了 clang-format 23。

```shell
pre-commit install
pre-commit run --all-files
```
