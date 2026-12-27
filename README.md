# OperatorLib

OperatorLib 是一个 C++17 静态算子库，提供 Add、MatMul、Conv2D、ReLU、Sigmoid、Softmax、Pooling 和 Resize 的 CPU 参考实现。

在 C++ 中可以用 `#include <operator_lib/operator_lib.hpp>` 引入全部公共接口，也可以只包含所需的头文件，例如 `<operator_lib/matmul.hpp>`。完整调用示例见 [examples/main.cpp](examples/main.cpp)。

## 在其他 C++ 项目中使用

两种接入方式都链接 `operator_lib::operator_lib`。选其中一种即可。

### 直接使用源码

假设算子库源码位于应用项目的 `third_party/OperatorLib`，在应用的 `CMakeLists.txt` 中写入以下内容。

```cmake
cmake_minimum_required(VERSION 3.16)
project(MyApp LANGUAGES CXX)

add_subdirectory(third_party/OperatorLib)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE operator_lib::operator_lib)
```

如果库在应用目录外，改用 `add_subdirectory("E:/Operator_Lib" "${CMAKE_CURRENT_BINARY_DIR}/operator_lib")`。第二个参数为库指定单独的构建目录。父项目构建应用时会自动编译算子库。

### 使用已安装的静态库

选择与应用的编译器、目标架构和运行库配置相匹配的安装目录。复制到其他位置时保留完整的 `include/` 和 `lib/` 目录，包括 `lib/cmake/OperatorLib/`。

```cmake
cmake_minimum_required(VERSION 3.16)
project(MyApp LANGUAGES CXX)

find_package(OperatorLib CONFIG REQUIRED)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE operator_lib::operator_lib)
```

配置应用时用 `CMAKE_PREFIX_PATH` 指定安装根目录。以 Visual Studio 2022 x64 为例，在应用目录运行以下 PowerShell 命令。

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_PREFIX_PATH=E:/Operator_Lib/install/msvc
cmake --build build --config Release
```

如果使用 MinGW，请选择 `MinGW Makefiles` 生成器和 `install/mingw` 安装目录。两个工具链应使用各自独立的构建目录。

## 从源码编译、测试和安装

在算子库根目录运行以下 PowerShell 命令。构建需要 CMake 3.16 或更高版本和支持 C++17 的编译器。独立构建默认启用测试。只需要库时，在首次配置时加上 `-DBUILD_TESTING=OFF`，并跳过 CTest 命令。

### Visual Studio 2022 x64

```powershell
cmake -S . -B build/msvc -G "Visual Studio 17 2022" -A x64
cmake --build build/msvc --config Release --parallel
cmake -E chdir build/msvc ctest -C Release --output-on-failure
cmake --install build/msvc --config Release --prefix "$PWD/install/msvc"
```

将后三条命令中的 `Release` 改为 `Debug` 即可追加安装调试库。两个版本分别为 `operator_lib.lib` 和 `operator_libd.lib`，下游项目按构建配置自动选择。

### MinGW

```powershell
cmake -S . -B build/mingw -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build/mingw --parallel
cmake -E chdir build/mingw ctest --output-on-failure
cmake --install build/mingw --prefix "$PWD/install/mingw"
```

生成的静态库为 `install/mingw/lib/liboperator_lib.a`。用以下命令单独编译 [示例项目](examples/CMakeLists.txt)，验证安装包可以被找到、链接和调用。

```powershell
cmake -S examples -B build/example-mingw -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$PWD/install/mingw"
cmake --build build/example-mingw
.\build\example-mingw\operator_lib_example.exe
```

示例将一个 2×3 矩阵与一个 3×1 向量相乘，预期输出 `14 32`。

## CMake 配置说明

| [根目录 CMakeLists.txt](CMakeLists.txt) 中的配置 | 作用 |
|---|---|
| `add_library(operator_lib STATIC ...)` | 将公共入口和参考后端编译到同一个静态库。示例和测试中的 `main()` 只属于各自的可执行文件。 |
| `add_library(operator_lib::operator_lib ALIAS operator_lib)` | 给源码构建的库提供带命名空间的名称，与安装后的目标名保持一致。 |
| `target_compile_features(... PUBLIC cxx_std_17)` | 库和链接该库的 CMake 目标都至少使用 C++17。 |
| `target_include_directories` | `BUILD_INTERFACE` 使用源码树的公共头文件，`INSTALL_INTERFACE` 使用安装目录下的公共头文件。`PRIVATE` 的 `src/` 只提供给库自身。 |
| `CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR` | 仅当算子库是顶层项目时注册测试和安装规则，避免影响父项目。 |
| `install(TARGETS ...)` 与 `install(DIRECTORY ...)` | 将静态库和公共头文件复制到安装目录。目录名由 `GNUInstallDirs` 提供。 |
| `install(EXPORT ...)` | 生成 `OperatorLibConfig.cmake` 和对应配置的库路径，供外部项目通过 `find_package` 加载。 |

### 新增算子

1. 在 `include/operator_lib/` 添加公共头文件，并在 `operator_lib.hpp` 中引入。
2. 将入口和后端的新增 `.cpp` 文件加入根目录的 `add_library` 源文件列表。
3. 在 [tests/CMakeLists.txt](tests/CMakeLists.txt) 注册测试。例如 `operator_lib_add_test(foo)` 编译 `foo_test.cpp`。如果测试程序用命令行参数选择用例，可以写成 `operator_lib_add_test(foo basic invalid)`。
4. 重新构建和测试。使用安装包的项目还需要重新安装该库。
