# Qwen4-9B-A3B v3 的量化与真机执行核验

本目录可以从 [Theunixroot 发布的 v3 权重](https://huggingface.co/Theunixroot/Qwen4-9B-A3B/tree/3cec23b4338aebbc78381891aac5423bcc6a228d) 生成 `Qwen4-9B-A3B-v3-Q3_K_M.gguf`。发布者已经把每层的专家从 256 个裁到 48 个，并继续训练了这个版本。[模型说明](https://huggingface.co/Theunixroot/Qwen4-9B-A3B/blob/3cec23b4338aebbc78381891aac5423bcc6a228d/README.md) 记录了长回答重复和科学推理准确率偏低的问题，选用这个模型做手机实验时应单独测试回答质量。

转换脚本读取五份原始高精度分片，用 [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) 合并并转换格式，再执行一次 `Q3_K_M` 量化。脚本从同一版本的 `Q4_K_M` 文件读取开头的 12,582,912 字节，用其中的张量目录、分词器和架构信息核对转换结果。

## 环境与目录

复现环境使用 64 位 Windows、Python 3.14 和 64 吉字节内存。建议在本机硬盘预留 65 吉字节可用空间。原始分片和中间文件各占约 18 吉字节，转换时写入的临时文件可能与中间文件同时存在。

在 PowerShell 中进入本目录，然后运行下列命令。`$work` 应指向仓库外的独立目录，因为下载的分片、编译工具和运行记录都会保存在该目录中。

```powershell
$work = Join-Path $HOME 'qwen4-v3-build'
py -3.14 -m venv "$work/env"
$python = Join-Path $work 'env/Scripts/python.exe'
& $python -m pip install --only-binary=:all: -r requirements.txt
& $python -m pip check
```

## 获取、转换和验证

[sources.json](sources.json) 固定了模型版本、下载文件的大小和摘要。`fetch` 会检查已经下载的文件，分片下载中断后可以重复执行同一条命令。脚本在校验通过后才解压工具包。

```powershell
foreach ($stage in 'fetch','convert','quantize','verify','smoke') {
    & $python -B build.py $stage --work $work
    if ($LASTEXITCODE -ne 0) { throw "Failed at $stage" }
}
Get-Content "$work/smoke.log" -Tail 20
```

- `convert` 会核对分片索引中的 975 个张量，并使用 `--outtype bf16 --use-temp-file --no-mtp --no-lazy`。这份权重没有额外的多词元预测头，所以转换时要显式关闭该头的导出。
- `quantize` 会逐字节比对 40 层的专家门控、上投影和下投影矩阵，以及输入词表、词组表和输出矩阵。脚本共比对 7,208,697,856 个参数，核对通过后再以 12 个线程运行 `llama-quantize`。
- `verify` 会对照发布者的文件头核实架构、分词器以及全部 882 个张量的名称和形状。脚本随后检查各张量的存储格式与偏移量，并核对成品的完整文件摘要。
- `smoke` 会在主机上运行 `--check-tensors`，并用 4,096 个词元的窗口测试一条加法题。程序的退出状态反映加载和生成流程是否成功。回答内容保存在 `smoke.log` 中。

如果成品已经存在，可以单独执行 `verify` 和 `smoke`。为保留原始结果，脚本会拒绝覆盖已经生成的模型文件。若摘要不同，先保留文件和日志，再对照清单检查输入分片与工具版本。

## 复现结果

| 项目 | 预期值 |
| --- | --- |
| 架构 | `qwen4exp` |
| 参数总数 | 8,999,892,096 |
| 模型主体 | 40 层，每层有 48 个路由专家，每个词元选择 8 个 |
| 中间文件 | `Theunixroot-Qwen4-9B-A3B-v3-BF16.gguf`，18,022,188,480 字节 |
| 成品 | `Qwen4-9B-A3B-v3-Q3_K_M.gguf`，4,554,687,616 字节 |
| 成品的 SHA-256(256 位安全散列算法, Secure Hash Algorithm 256-bit, 用完整文件计算的校验指纹) | `b9f1c8a464830004678bd7a3e6d87b0881f868803c452fdbd2d5859b904a7373` |
| 专家权重 | 门控和上投影共 80 个 `Q3_K` 张量。下投影包括 38 个 `Q4_K` 和 2 个 `Q5_K` 张量 |
| 词组表 | `per_layer_token_embd.weight`，宽度 128，共 1,185,792 行，格式为 `Q4_0` |

## Hexagon 分层检查

`htp_check.py` 按 `--layers` 计算预期分配的层号，所以这个值必须与推理程序的 `n_gpu_layers` 一致。[分配代码](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-model.cpp#L1949-L1974) 会把输出层计入这个参数。例如，设成 19 时，模型主体分到第 22 至 39 层，编号从 0 开始。脚本会根据 [设备内存布局](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-hexagon/ggml-hexagon.cpp#L995-L1003) 估算权重占用。在默认重排方式下，这组权重约占 2,392,662,784 字节。设备缓存、运行时工作区和通信队列会额外占用内存。

```powershell
$source = Join-Path $work 'upstream/llama.cpp-b13171'
$model = Join-Path $work 'Qwen4-9B-A3B-v3-Q3_K_M.gguf'
& $python -B htp_check_test.py
& $python -B htp_check.py --source $source --model $model --layers 19
```

要核实执行层号，可以在编译真机测量程序时启用 `CB_DEVICE_BENCH`，并为该进程设置 `GGML_HEXAGON_PROFILE=1` 和 `GGML_HEXAGON_VERBOSE=0`。日志回调须保留全部错误及含 ` profile-op ` 的调试行。测量程序应从启动到正常退出完整保存标准错误流，包括 `bench begin`、`bench sample` 和 `bench end`。逐算子记录会增加开销，测速度时应关闭该选项。

以下命令中的 `run.stderr` 存放单次进程的完整记录，`$runExitCode` 应使用该进程的实际退出码。

```powershell
& $python -B htp_check.py --source $source --model $model --layers 19 `
    --log "$work/run.stderr" --exit-code $runExitCode
```

[设备端代码](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-hexagon/htp/main.c#L1399-L1448) 会在执行算子前后读取硬件周期计数，并把整批的状态传回主机。[主机端代码](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-hexagon/ggml-hexagon.cpp#L1900-L1908) 收到失败响应时也可能打印周期记录，所以脚本会拒绝失败进程、设备错误和算子数不完整的批次。

脚本只在一次回答的开始和结束之间统计执行记录。它把首次采样之前的记录归入 `prefill`，把后续记录归入 `decode`。每个阶段的结果按层号去重。

| 字段 | 统计范围 |
| --- | --- |
| `weighted_matrix_layers` | 有矩阵乘法实际消耗了硬件周期，且输入权重的名称、形状和格式与模型一致的层 |
| `expert_gate_up_down_layers` | 在该阶段中，路由专家的门控、上投影、下投影都有执行记录的层 |
| `output_weight_hits` | 输出权重单独记录的执行次数 |
| `witness` | 可回查的日志行号、设备、算子、输入权重、执行核与周期数 |

如果一个层仅有部分矩阵运算交给了 Hexagon，该层也会出现在 `weighted_matrix_layers` 中。要确认哪项运算在设备上完成，可以按 `witness` 的行号核对原始记录。
