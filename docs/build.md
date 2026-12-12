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

运行 `python -m unittest discover -s tests -v` 可以核对安卓联网权限、模型文件清单、文档链接和 Git 忽略规则。运行这组测试只需 Python 和 Git。

`python android/build.py --test` 会编译应用并在本机执行 Java 测试，覆盖七款模型的参数组合、旧版对话迁移、思考模板、Markdown 渲染、图片尺寸、日志过滤和代码片段定位。这一步可以单独运行，无须模型文件或调试签名。

要验证原生算法，请在已安装 Visual Studio 桌面 C++ 开发工具的 64 位开发者命令提示符中运行以下命令。

```bat
native\attention\tests\test.cmd
native\session\tests\test.cmd
```

两组测试使用合成输入并在电脑上运行。注意力测试会分别启用和关闭融合运算，检查历史选块、因果遮罩、缓存刷新和配置错误。启动参数测试会检查 408 组有效配置并拒绝 4,773 组错误配置。图像测试用模拟组件检查一至三张图片的次序、位置计数、上下文上限和非法输入。真机速度与识图结果见[实测记录](measurements.md)。

如果电脑支持 OpenCL(开放计算语言, Open Computing Language, 允许应用把计算任务发给图形处理器的接口) 1.2 和半精度读取，可以在同一个开发者命令提示符中运行 `python native/attention/tests/joint_test.py`。该测试在本机显卡上执行八组注意力计算，用双精度结果核对输出。测试以模拟组件代替 Hexagon，并向其中注入数值偏差和无穷值，检查计算失败时能否及时中止。
