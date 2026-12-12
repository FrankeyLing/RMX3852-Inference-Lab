# 千问 4 词组嵌入表的按行读取实验

工具只接受 [Unsloth 的这两个分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_S)。原版使用 [llama.cpp b13171 的词组索引](https://github.com/ggml-org/llama.cpp/blob/b13171/src/models/qwen4exp.cpp#L1449-L1498)。改版在加载模型时预先分配 4,096 个缓存槽，每槽存放 72 字节原始量化数据。每次读取前，程序会合并本批未命中行的预取范围，随后按原顺序把行复制到本批的小表。表满时会先淘汰最久未访问的行。小表和工作空间单独分配。系统文件页缓存也会占用内存，所以进程的实际内存用量可以超过行缓存容量。

## Windows 构建与验证

先在主仓库按构建说明准备 b13171 骁龙运行库和原生调度库。请将下面的 $repo 设置为仓库根目录，将 $ndk 设置为安卓原生开发工具 r30 的根目录。以下命令在本目录运行，使用 Python 3.11 或更新版本、Git 和 Visual Studio 2022 的 64 位 C++ 工具。

~~~powershell
Invoke-WebRequest 'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13171' -OutFile b13171.tar.gz
python prepare.py --archive b13171.tar.gz
python build.py --repo "$repo" --ndk "$ndk" --jobs 5
.\test_rows.cmd
.\host_test.cmd
~~~

准备脚本会校验上游源码压缩包的摘要。构建脚本会在新副本中生成补丁 qwen4exp-fixed4096.patch 并检查补丁能否应用到原版源码。主机测试会用参考实现检查缓存顺序和逐次命中情况，再比较同一批原始行与缓存行经过上游解量化算子后的每个输出字节。主机测试要求处理器支持 256 位向量扩展第二版。

## 设备上的运行环境

程序在非特权账户下运行。下面的 shell 变量分别指向两个经校验的模型分片所在目录、主仓库构建的调度库目录、官方运行库目录和改版运行库目录。调度库目录须包含 libggml-base.so，改版目录仅放本次构建出的 runtime/libllama.so。请将两个程序的输入设为相同的测试帧，并将诊断日志与标准输出分开保存。

~~~sh
export ADSP_LIBRARY_PATH="$vendor"
export GGML_HEXAGON_LIBHTP_DIR="$vendor"
export LD_LIBRARY_PATH="$base:$vendor:/vendor/lib64"
sh verify.sh "$models"
./flashprobe "$models" load-only 65536
./flashprobe "$models" stream-verify 65536 CPU 0 4 256 128
export LD_LIBRARY_PATH="$fixed:$base:$vendor:/vendor/lib64"
./flashprobe-fixed "$models" stream-verify 65536 CPU 0 4 256 128
~~~

启动参数依次为模型目录、模式、启动时词组嵌入表的驻留上限（每单位 1,024 字节）、设备、卸载层数、线程数、批大小和微批大小。中央处理器取 CPU 和 0。选用 HTP0 时须显式指定 1 至 40 层。上下文固定为 4,096 个词元，关闭多词元预测和专家设备缓存。程序会核对映射权限、文件身份、偏移和张量大小，并确认额外预测层的 30 个张量没有分配。第一分片的系统预读可能覆盖被跳过的张量。

- 首次验证请用 stream-verify。改版会对照原始映射逐行复查设备实际收到的两个输入张量。两版都会记录每个生成位置的全词表分数指纹 logits_fnv64，便于核对同一输入下的输出。
- 计时请用 stream-time 和普通版程序。后缀为 -diag 的独立程序会同步读取每层专家编号，记录位置从 0 开始的 X 行。每个位置的 pages 和 absent_pages 分别为选中专家涉及的页数和当时未驻留的页数。多个位置可能选择相同专家，直接相加会重复计数。无法读取时两项为 -1。第 39 层只为请求输出分数的位置计算专家。
- 校验文件会预热系统缓存。若要测量从闪存重新读入的时间，请先确认所有使用这两份分片的进程都已退出，再运行 ./flashcache "$models" --idle。程序持有两个分片的独占锁后才请求系统回收这两个文件的页。只有退出码为 0 且末行 cold=1 时，两个分片在回收后的采样中才都没有驻留页。其余情况只记录新进程启动。

## 连续输入与结果

每轮先写一行 S、输入字节数、最多生成的词元数，各字段之间用一个空格分隔。行尾写换行符，再立即写入指定长度的文本字节。程序不会添加任何标记，能直接识别模板中的特殊词元。输出上限为 0 时只预填输入。下面的 Python 示例按[千问官方兼容模板](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja)关闭思考。

~~~python
def frame(question, previous, limit):
    prefix = {
        "first": "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
        "eog": "\n",
        "limit": "<|im_end|>\n",
    }[previous]
    body = (prefix + "<|im_start|>user\n" + question +
            "<|im_end|>\n<|im_start|>assistant\n<think></think>").encode("utf-8")
    return f"S {len(body)} {limit}\n".encode("ascii") + body
~~~

程序先发送 R。每轮从 B 开始，每次预填后发送 P，每次采样后发送 T。请将 T 的 hex 字段还原为字节后按顺序拼接，再解码整段文本。空字节串记为短横线。结束词元也计入生成数。收到 D 时，最后一个词元已写入连续上下文。若 reason=eog 且 last_id=248046，就用上例中的 eog 追加下一轮。若 reason=limit，就用 limit 补齐结束标记。若模型产生其他停止标记，请结束本次会话。退出时输入一行 Q。

us 使用单调时钟，单位为微秒。pos 表示已送入模型的词元总数。T 的统计截止到本次采样之前，D 包含末词元的提交开销。read_bytes 记录系统为整个进程统计的累计存储读取字节数，hwm_kib 记录进程驻留内存峰值，每单位 1,024 字节。hits、misses 和 evictions 是改版行缓存累计命中、未命中和淘汰的行数。原版不提供的计数填 -1。

## 离线专家路由回放

诊断程序的完整标准输出记录了每层实际选中的专家。回放脚本会原样采用这些编号和记录顺序。请保留从 R 到最后一个 D 的全部行，并把文件留在本机，因为其中也有生成的内容。下面的命令在本目录运行，$models 指向两个已校验的分片，$trace 指向一份完整记录。输出目录须为新目录。

~~~powershell
python test_replay_experts.py --models "$models"
python replay_experts.py --models "$models" --trace "$trace" --out replay-results
~~~

脚本核对文件大小和含填充的文件头摘要，按量化块长度计算每个专家的三个张量片段。主模型 40 层共含 120 个可选专家张量，占 7,398,752,256 字节。共享专家和额外预测层不计入预算。脚本还会核对每层和每个位置的记录是否完整。若诊断程序报告了覆盖页数，脚本会逐条核对覆盖范围。

每档预算从空缓存开始，后续各轮沿用同一份缓存，容量不足时先淘汰最久没有访问的内容。脚本分别模拟以下两种缓存，每种都可独立使用完整预算。

| 缓存单位 | 回放方式 | 输出字段 |
|---|---|---|
| 整个专家 | 缓存键为层号和专家号，容量按三个张量片段的实际字节数扣减。 | expert_hit_pct、payload_miss_bytes |
| 文件页 | 页长来自 R 行的 page_size。脚本按 X 行原顺序访问每个专家的门控、上投影、下投影权重，在每个片段内按页号递增访问。同一条 X 行中的重叠页只访问一次。 | page_hit_pct、page_miss_bytes |

layout.json 给出输入摘要、各张量的文件偏移和单个专家的字节跨度。tokens.csv 按位置列出每个词元的命中与缺失。summary.csv 中的 turn 从 1 开始，0 用于整段对话。命中率按总请求数加权，前缀为 mean_token_ 的两列对各词元等权平均。后缀为 per_token 的列给出每个词元的平均缺失字节数。mib 列的每个单位为 1,048,576 字节。

阶段 prefill 指输入预填，generation 包括所有生成词元的提交。要单独查看生成阶段的完整 40 层计算，可以选 decode。每轮末词元的提交无需再次预测，所以只在 39 层访问可选专家，单独列为 terminal。all 汇总了输入和生成。

**缺失字节是离线模拟值。** 设备可能已经预读部分权重，其他任务也可能占用文件页缓存。进程实际读盘量应使用普通计时程序相邻帧的 read_bytes 差值，其中也包括专家权重以外的数据。

## 许可

本目录中的实验代码沿用主项目的许可，见 LICENSE。补丁涉及的上游代码适用 LICENSE.llama.cpp。模型文件和预编译运行库须从各自的发布方另行获取。
