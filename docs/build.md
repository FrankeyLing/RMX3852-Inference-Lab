# Windows 构建与测试

2.9.9 版（版本号 22）的完整构建需要 64 位 Windows、Python 3.11 或更新版本、Git、Java 21 开发工具和下列安卓工具。Python 脚本只使用标准库。构建时不需要模型文件。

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

请在仓库根目录依次执行以下步骤。2.9.7 的实测配置包含千问 4 原版，使用 `--expert-advice before`。如果只需要原有的 11 款模型，完成通用构建后即可运行 `python android/build.py` 打包。

### 通用构建

如需开启调试档位，请在交互式终端运行一次 `python android/configure_limits.py`，按提示输入两次自定密码。脚本会将随机盐和密码校验值写入 `.local/limits.bin`。若已有此文件，就可以跳过密码配置。若打包时缺少此文件，应用就会停用调试开关。调试密码只限制应用内的设置，不加密聊天记录和模型文件。

以下命令会准备官方运行库、编译调度库和通用推理进程，再运行应用测试。请逐行检查执行结果。遇到错误时应先停止，否则后续步骤可能会用到上次构建的文件。

```powershell
python tools/runtime.py
if ($LASTEXITCODE) { throw '运行库准备失败' }
python native/attention/build.py
if ($LASTEXITCODE) { throw '调度库构建失败' }
python native/session/build.py
if ($LASTEXITCODE) { throw '通用推理进程构建失败' }
python android/build.py --test
if ($LASTEXITCODE) { throw '应用测试失败' }
```

如果已经下载了[官方骁龙运行库压缩包](https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-android-arm64-snapdragon.tar.gz)，可以将第一步换成下面的命令。请把文件参数改为实际位置。

```powershell
python tools/runtime.py --archive llama-b13171-bin-android-arm64-snapdragon.tar.gz
```

准备脚本会验证整个压缩包的字节数和摘要，再把选定的文件写入 `.deps/`。原生构建会检查上游导出符号和 22 个图像库入口，并在 `build/native/` 下生成 `libggml-base.so` 和 `libsession.so`。完整安装包也使用这两个文件。

### 千问 4 原版与完整安装包

原版的独立运行库需要用同一版本的上游源码编译。请在刚才的 PowerShell 窗口执行以下命令。如果已经下载过 `b13171.tar.gz`，可以将它放在 `tools/qwen4_flash/` 下，跳过下载命令。准备脚本会核对源码压缩包的完整摘要。

```powershell
$repo = (Get-Location).Path
$probe = Join-Path $repo 'tools/qwen4_flash'
$archive = Join-Path $probe 'b13171.tar.gz'
Invoke-WebRequest -UseBasicParsing -Uri 'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13171' -OutFile $archive -ErrorAction Stop
python tools/qwen4_flash/prepare.py --archive "$archive"
if ($LASTEXITCODE) { throw '上游源码校验失败' }
python tools/qwen4_flash/build.py --repo "$repo" --ndk "$env:ANDROID_NDK_ROOT" --jobs 5
if ($LASTEXITCODE) { throw '独立运行库构建失败' }
python native/session/build.py --flash "$probe" --expert-advice before
if ($LASTEXITCODE) { throw '原版推理进程构建失败' }
python android/build.py --flash
```

`--jobs 5` 指定并行编译的任务数，可选范围为 1 至 8。首次构建必须完整编译，才能生成原版推理进程所需的 45 个目标文件。`--link-only` 会复用已有目标文件，所以首次构建或更改源码后都应省略该选项。

原生构建命令中的 `--flash` 指向独立工具目录。脚本会核对按行缓存补丁、头文件和重新链接的独立运行库摘要。它会为应用单独重编包含词组表的编译单元，启用应用存储的文件映射检查，然后生成 `build/native/libsession-flash.so` 和 `build/native/libllama-flash.so`。

打包时请使用不带路径的 `--flash`，这样安装包就会包含这两个文件。只有千问 4 原版会启动独立推理进程。[模型清单](models.md#千问-4-原版分片)说明了两份分片的导入与校验方法。

### 专家权重的读取设置

千问 4 原版为每个词元选用部分专家。启用随机读取建议后，程序会向系统标出专家权重所在的文件页，以减少对相邻权重的预读。以下三档都会核查第一份分片中 120 个专家张量的位置，并通过 `/proc/self/smaps` 检查内核实际标记的范围。校验失败时，进程会报错退出。

| `--expert-advice` 的取值 | 随机读取建议的生效时间 |
|---|---|
| `before`（2.9.7 实测配置） | 模型映射完成后、首次处理输入前 |
| `after-prefill` | 首次输入全部处理并同步后、生成首个词元前，此后同一进程的追问也会沿用 |
| `off` | 全程保持系统原设置，用于对照 |

省略 `--expert-advice` 会跳过第一份分片的专家区映射检查，所以对照实验应显式指定 `off`。切换档位后要重新编译原版推理进程并运行 `python android/build.py --flash`。三个档位会写入同一个输出文件。

### 安装包与本地签名

构建脚本会将安装包写入 `build/android/codebook.apk`。首次打包时，脚本会在 `.local/` 中生成本地调试密钥和口令文件。后续构建需要这两个文件才能沿用同一签名。Git 会忽略整个 `.local/` 目录。请将密钥、口令和调试校验文件保留在本机，避免与源码一起发布。构建和测试命令都不会自动安装应用或操作手机。

## 主机测试

在仓库根目录运行 `python -m unittest discover -s tests -v` 可以核对模型张量大小与文件结构、安卓联网权限、模型文件清单、文档链接和 Git 忽略规则。2.9.7 在 Git 工作树中通过了全部 8 项测试。这组测试只需要 Python 和 Git。

`python android/build.py --test` 会编译应用并在本机执行 Java 测试，不需要原生库、模型文件或调试签名。2.9.7 通过了 115 组模型、窗口与注意力组合和 2,176 组输出额度检查。调试模式测试接受了 3,145 组有效配置，拒绝了 6,935 组无效配置。测试也覆盖了实时词元计数、设备读数与调试快照、旧版对话迁移、思考模板、Markdown 渲染、图片尺寸、日志过滤和代码片段定位。

要验证原生算法，请在已安装 Visual Studio 桌面 C++ 开发工具的 64 位开发者命令提示符中运行以下命令。

```bat
native\attention\tests\test.cmd
native\session\tests\test.cmd
```

两组测试使用合成输入并在电脑上运行。注意力测试会分别启用和关闭融合运算，检查历史选块、因果遮罩、缓存刷新和配置错误。2.9.9 的原生会话测试按调试开关的三种状态分别核对启动参数和输出额度。带图测试覆盖四个模型选项、各自的视觉组件和图片词元范围。

| `CB_DEBUG_LIMITS` 的设置 | 接受的有效配置 | 拒绝的无效配置 | 输出额度检查次数 |
|---|---:|---:|---:|
| 未设置 | 652 | 7,257 | 6,544 |
| `0`（关闭） | 652 | 7,257 | 6,544 |
| `1`（开启） | 1,085 | 10,362 | 11,520 |

原生会话测试也会检查三档专家读取设置、文件身份、映射边界和随机读取标记的覆盖范围。图像测试用模拟组件检查一至三张图片的次序、位置计数、上下文上限和非法输入。真机速度与识图结果见[实测记录](measurements.md)。

要单独核对按行缓存，请在仓库根目录运行以下命令。两项测试需要 Visual Studio 2022 的 64 位 C++ 桌面开发工具。第二项测试会读取 `tools/qwen4_flash/b13171.tar.gz`，并用支持第二代高级向量扩展的处理器逐字节比较缓存读取和原始读取的结果。

```powershell
.\tools\qwen4_flash\test_rows.cmd
.\tools\qwen4_flash\host_test.cmd
```

如果两份分片都在本机，可以将 `$models` 设为它们所在的目录，再运行 `python tools/qwen4_flash/test_replay_experts.py --models "$models"`。2.9.7 的离线专家路由回放通过了 6 项测试。省略 `--models` 会跳过读取真实文件头的那一项。[按行读取实验说明](../tools/qwen4_flash/README.md)提供了回放命令和记录格式。

单独运行 `python native/session/build.py --measure` 可以生成 `build/native/tests/measure/session_measure`，用于采集人工测试题的逐词时间、存储读取量、峰值内存和运算记录。词元编号可以还原输入以外的生成内容，所以测量程序只能用于公开测试题。使用 `--compare` 会另行生成 `session_compare`，仅接受两份剪枝模型。此程序使用 4,096 个词元的窗口、5 个线程、256 个词元的批次和 128 个词元的微批次，最多输出 32 个词元。可在纯中央处理器与仅将输出层交给 Hexagon 的配置间对照。应用打包时不会包含这两个程序。

如果电脑支持 OpenCL(开放计算语言, Open Computing Language, 允许应用把计算任务发给图形处理器的接口) 1.2 和半精度读取，可以在同一个开发者命令提示符中运行 `python native/attention/tests/joint_test.py`。该测试在本机显卡上执行八组注意力计算，用双精度结果核对输出。测试以模拟组件代替 Hexagon，并向其中注入数值偏差和无穷值，检查计算失败时能否及时中止。
