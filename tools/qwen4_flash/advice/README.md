# 千问 4 专家权重的随机读取对照

千问 4 每层从 256 个专家中选出 8 个参与计算。一个专家的权重分布在三组矩阵中，所以计算下一个词元的分数时，40 层共会选中 960 个切片。这些切片总共占 231,211,008 字节。如果内核在每个缺页位置都预读大片相邻数据，就可能把没有选中的专家也读入内存。

这组对照只改变第一分片中专家权重所在页面的[随机读取建议](https://man7.org/linux/man-pages/man2/madvise.2.html)。程序沿用[上级实验](../README.md)的 4,096 行词组缓存、完整注意力和中央处理器推理路径。首轮预填是模型第一次整批读取输入的阶段。此时一批词元可能会选中许多专家，所以减少预读也可能让批量读取变慢。

| 程序 | 专家区的读取策略 |
|---|---|
| `flashprobe-fixed` | 全程保留上级程序的读取建议 |
| `flashprobe-fixed-expert-random` | 完成初始化后，在首轮预填前设置随机读取 |
| `flashprobe-fixed-expert-after-prefill` | 首轮最后一批输入同步完成后、首次采样前设置随机读取，后续追问沿用该设置 |

## 构建与校验

先按[上级构建说明](../README.md)准备源代码和运行库。以下命令从仓库根目录执行，使用相同的 Python、Git、Visual Studio 和安卓原生开发工具 r30。若工具安装在其他位置，请先把 `$ndk` 改为实际根目录。

~~~powershell
$repo = (Get-Location).Path
$ndk = Join-Path $repo '.deps/android-ndk-r30'
.\tools\qwen4_flash\advice\test.cmd
python -B tools/qwen4_flash/advice/build.py --repo "$repo" --ndk "$ndk" --when before
python -B tools/qwen4_flash/advice/build.py --repo "$repo" --ndk "$ndk" --when after
~~~

构建脚本会校验上级源码和三个运行库的摘要，再把 `expert_read.patch` 应用到临时副本中的 `probe.cpp` 和 `stream.hpp`。脚本在链接后会检查动态依赖和可执行文件的摘要。只有校验通过，脚本才会把新文件放入本目录的 `obj` 子目录。所有预期摘要都列在 `build.py` 中。

| 切换时机 | 字节数 | SHA-256(256 位安全散列算法, Secure Hash Algorithm 256-bit, 根据文件内容生成可用来核对版本的指纹) |
|---|---:|---|
| 首轮预填前 | 566,392 | `1933a23a7b043f12146519ce568181f91752893f13bc3180b2b07933ac742d12` |
| 首轮预填后 | 567,544 | `205ed78fc0ac0bc121356e3815b50c264e695bf705c927c3784de32e8f956a4c` |

主机测试会模拟 4,096 和 16,384 字节的页面。测试包含 32 组无效映射，例如文件被替换、路径相同但文件身份发生变化、映射缺页或内核没有返回随机读取标记。

## 设备上的对照方法

两个程序只接受[上级实验指定的分片](../shards.json)。运行前须按上级说明核对这两份文件的完整摘要，并使用同一份改版运行库。把三个测试程序放在设备上的同一目录后，从该目录执行以下命令。`$models` 指向模型目录，`$frames` 指向同一份[多轮输入](../README.md)。每条命令都会启动一个新进程。

~~~sh
./flashprobe-fixed "$models" stream-verify 65536 CPU 0 4 256 128 < "$frames" > base.trace 2> base.log
./flashprobe-fixed-expert-random "$models" stream-verify 65536 CPU 0 4 256 128 < "$frames" > before.trace 2> before.log
./flashprobe-fixed-expert-after-prefill "$models" stream-verify 65536 CPU 0 4 256 128 < "$frames" > after.trace 2> after.log
~~~

正式计时前要逐个核对三组生成词元和候选分数指纹。计时可统一改用 `stream-time`。前一次运行可能让部分文件页留在系统缓存中，因此每组测试都应记录启动前的缓存条件。

程序会核对第一分片的锁定文件、路径、设备号、索引节点、映射权限和文件偏移。120 个专家张量必须在文件中连续排列，从字节偏移 359,859,296 开始，到偏移 7,758,611,552 之前结束。程序会把这个区间向两侧扩到页边界。若页大小为 4,096 字节，实际设置的范围就有 7,398,756,352 字节。程序会检查内核返回的 [`VmFlags` 中的 `rr` 标记](https://man7.org/linux/man-pages/man5/proc_pid_smaps.5.html)，并在每次追问的预填前复查。若标记或范围有误，程序就会停止。

## 日志和计时

两种切换程序都会将 `PASS first_read_advice=random scope=experts` 和 `vmflags_rr=verified` 写入标准错误日志。首轮预填后切换的程序会额外写出 `PASS expert_switch=after_first_prefill`，其中 `pos` 是已经处理的输入词元数，`duration_us` 是切换和检查耗时，单位为微秒。

程序在首轮最后一条 `P` 记录写完后切换时，首轮首词元延迟就会包含切换耗时。即使首轮只做预填，程序也会在这一轮完成预填后切换。统计逐词生成速度时，可以比较相邻两条 `T` 记录的时间差。最后一条 `T` 到 `D` 之间的耗时对应末词元提交，这一步不会再请求下一词元的分数。

读盘量使用[进程读盘计数](https://man7.org/linux/man-pages/man5/proc_pid_io.5.html)的差值。这个计数包含进程从所有文件读入的数据，所以每段读盘量中可能也有其他权重的读取。
