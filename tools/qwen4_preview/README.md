# Qwen4-9B-Preview 的高精度重建与量化

这套脚本在 Windows 上从 [Qwen4-35B-A3B 的原始权重](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)重建 [AGofficial 的预览版](https://huggingface.co/AGofficial/Qwen4-9b-Preview/blob/d1dce3b186b28cff5f226a9dcd6fa0c3f3ee3f7a/Qwen4-9B-Preview.gguf)。脚本会把重建的 8,999,835,008 个高精度参数量化一次，生成本地版本 `Qwen4-9B-Preview-Q3_K_M.gguf`。原作者发布的是一份混合量化文件。重建时用它核对专家顺序、词组表和对话模板。

## 重建依据

1. **专家顺序。** 路由矩阵的每一行都对应一个专家。原模型的每层有 256 行，预览版保留其中 48 行。脚本逐行检查预览版的 32 位浮点值能否精确还原为原始 16 位浮点值，再逐字节查找原行。40 层共 1,920 个位置都要唯一匹配。脚本只下载选中专家的门控、上投影和下投影，以及所有保留的共享模块。
2. **词组表。** 预览版的词组表按 16 个哈希头组织，每个头都用独立的编号范围查表。脚本依次扫描原模型的 160,003,584 行，并用固定版本的 `ggml_quantize_chunk` 生成 `IQ4_NL` 行编码。同一头内编码的 72 个字节全部相同才算匹配。脚本把原始高精度行复制到预览版相应的位置。1,185,287 个非空位置对应 1,180,921 个不同的来源行，另外 59 个全零位置保留零向量。
3. **对话和模型结构。** 预览版与原模型当前版本的思考标记位置不同，所以脚本会直接保留预览版的对话模板。脚本还会核对 882 个张量的名称和形状、全部路由行、分词表以及模型配置。转换时明确记录额外预测层数为零。

## Windows 构建

复现实验使用 64 位 Windows、Python 3.14.10 和 [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)。首次运行需要下载约 62 吉字节的模型数据。因为下载缓存、高精度中间文件和转换临时文件会同时占用硬盘，建议预留 130 吉字节可用空间。脚本会把权重和缓存写入命令指定的工作目录。首次运行应选空目录，后续可以复用该目录。

请在本说明所在目录打开 PowerShell，使用下面的命令。目录中的 [sources.json](sources.json) 记录了发布者、固定提交、下载地址和文件摘要。

```powershell
$build = Join-Path $HOME 'ModelBuild\Qwen4Preview'
New-Item -ItemType Directory -Force -Path $build | Out-Null
python -m venv "$build\env"
$python = Join-Path $build 'env\Scripts\python.exe'
& $python -m pip install -r requirements.txt
$sources = Get-Content -Raw sources.json | ConvertFrom-Json
Invoke-WebRequest -Uri $sources.converter.source.url -OutFile "$build\source.zip"
Invoke-WebRequest -Uri $sources.converter.runtime.url -OutFile "$build\runtime.zip"
& $python -B rebuild.py --work-dir "$build\work" --source-zip "$build\source.zip" --runtime-zip "$build\runtime.zip" --workers 12 --match-threads 7
```

命令使用 12 个并发下载线程和 7 个词组匹配线程。传输中断后，可以重新执行最后一行。脚本会复用已完整写入的分段，并在转换前核对重建结果的摘要。请保持 Python 的断言检查开启，因为脚本会在遇到重复映射、缺行或结构差异时中止。

## 产物校验

运行结束后，工作目录中的 `Qwen4-9B-Preview-Q3_K_M.gguf` 就是量化结果。脚本会用 [sources.json](sources.json) 中的 `output.q3` 核对字节数及完整摘要，并使用本机处理器检查张量和运行一道短算术题。词组表每行只有 128 个值，凑不够 `Q3_K` 每个量化块需要的 256 个值，所以量化程序会对这张表采用 `Q4_0`。

工作目录中的 `experts.json` 按层和路由顺序记录原专家编号。`ple-rows.npy` 按预览版词组槽位记录原始行号，空槽用负一标记。原模型及预览版均标注 Apache 2.0 许可。分发权重前请核对[原模型许可](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE)和[预览版说明](https://huggingface.co/AGofficial/Qwen4-9b-Preview/blob/d1dce3b186b28cff5f226a9dcd6fa0c3f3ee3f7a/README.md)。
