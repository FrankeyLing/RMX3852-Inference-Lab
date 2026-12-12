# Windows 构建与测试

完整构建使用 64 位 Windows、Python 3.11 或更新版本、Java 21 开发工具和下列安卓工具。脚本只使用 Python 标准库。首次准备运行库可以联网下载，也可以直接指定已下载的官方压缩包。

## 工具位置

请在同一个 PowerShell 窗口里配置环境变量。表中的变量指向本机安装位置，目录可以放在仓库外。

| 变量 | 内容 |
|---|---|
| `JAVA_HOME` | Java 21 开发工具根目录，其中应有 `bin/javac.exe` |
| `ANDROID_BUILD_TOOLS` | 安卓构建工具 35 的目录，其中应有 `aapt2.exe`、`zipalign.exe`、`lib/d8.jar` 和 `lib/apksigner.jar` |
| `ANDROID_JAR` | 安卓平台 35 的 `android.jar` 文件 |
| `ANDROID_NDK_ROOT` | 安卓原生开发工具 r30 根目录，其中应有 `toolchains/llvm/prebuilt/windows-x86_64/bin` |

如果已经设置了 `ANDROID_HOME` 和 `JAVA_HOME`，可以用下面的示例配置其他工具。请把示例中的版本目录改为已安装的目录名。

```powershell
$env:ANDROID_BUILD_TOOLS = Join-Path $env:ANDROID_HOME 'build-tools/35.0.0'
$env:ANDROID_JAR = Join-Path $env:ANDROID_HOME 'platforms/android-35/android.jar'
$env:ANDROID_NDK_ROOT = Join-Path $env:ANDROID_HOME 'ndk/30.0.16248370'
```

## 构建步骤

请在仓库根目录依次运行以下命令。任一步失败时应先解决报错，否则后续步骤可能用到旧的编译结果。

```powershell
python tools/runtime.py
python native/attention/build.py
python native/session/build.py
python android/build.py --test
python android/build.py
```

如果已经下载了[官方骁龙运行库压缩包](https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-android-arm64-snapdragon.tar.gz)，可以将第一步换成下面的命令。请把文件参数改为实际位置。

```powershell
python tools/runtime.py --archive llama-b13171-bin-android-arm64-snapdragon.tar.gz
```

准备脚本会验证整个压缩包的字节数和摘要，再把选定的文件写入 `.deps/`。原生构建会检查上游导出符号和图像库入口。打包时，程序会用本地编译的调度库替换上游同名库，将推理进程作为 `libsession.so` 放入安装包。

最终安装包为 `build/android/codebook.apk`。首次构建时自动生成的本地调试密钥和口令文件保存在 `.local/`。后续构建需要这两个文件才能沿用同一签名。请将它们留在本机，避免与源码一起发布。构建和测试命令都不会自动安装应用或操作手机。

## 主机测试

如需开启调试档位，请在仓库根目录运行一次 `python android/configure_limits.py`，按提示输入两次本机密码，再构建安装包。脚本用随机盐和密码生成 `.local/limits.bin`。安装包只包含校验值与盐。若本地没有配置校验文件，调试开关会停用。配置文件已经由版本控制忽略，公开仓库不分发该文件。调试开关限制的是应用内的设置，不对聊天记录或模型文件加密。

运行 `python -m unittest discover -s tests -v` 可以核对安卓联网权限、模型文件清单、文档链接和 Git 忽略规则。运行这组测试只需 Python 和 Git。

`python android/build.py --test` 会编译应用并在本机执行 Java 测试，覆盖模型参数组合、设备读数与调试快照、旧版对话迁移、思考模板、Markdown 渲染、图片尺寸、日志过滤和代码片段定位。这一步可以单独运行，无须模型文件或调试签名。

要验证原生算法，请在已安装 Visual Studio 桌面 C++ 开发工具的 64 位开发者命令提示符中运行以下命令。

```bat
native\attention\tests\test.cmd
native\session\tests\test.cmd
```

两组测试使用合成输入并在电脑上运行。注意力测试会分别启用和关闭融合运算，检查历史选块、因果遮罩、缓存刷新和配置错误。启动参数测试分别检查开关缺省、关闭和开启三种情况。普通模式下，每轮会通过 555 组配置，拒绝 6,480 组配置。调试模式下会通过 920 组配置，拒绝 8,923 组配置。图像测试用模拟组件检查一至三张图片的次序、位置计数、上下文上限和非法输入。真机速度与识图结果见[实测记录](measurements.md)。

单独运行 `python native/session/build.py --measure` 可以生成 `build/native/tests/measure/session_measure`，用于采集人工测试题的逐词时间、存储读取量、峰值内存和运算记录。词元编号可以还原输入以外的生成内容，所以测量程序只能用于公开测试题。使用 `--compare` 会另行生成 `session_compare`，仅接受两份剪枝模型。此程序使用 4,096 个词元的窗口、5 个线程、256 个词元的批次和 128 个词元的微批次，最多输出 32 个词元。可在纯中央处理器与仅将输出层交给 Hexagon 的配置间对照。应用打包时不会包含这两个程序。

如果电脑支持 OpenCL(开放计算语言, Open Computing Language, 允许应用把计算任务发给图形处理器的接口) 1.2 和半精度读取，可以在同一个开发者命令提示符中运行 `python native/attention/tests/joint_test.py`。该测试在本机显卡上执行八组注意力计算，用双精度结果核对输出。测试以模拟组件代替 Hexagon，并向其中注入数值偏差和无穷值，检查计算失败时能否及时中止。
