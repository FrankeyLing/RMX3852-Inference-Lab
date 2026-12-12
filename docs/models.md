# 模型与视觉组件

点「选择模型文件」导入下载的模型。添加其他模型时，可以点顶部的「本地对话」，再选「导入本机模型或图片识别组件」。每次只加载一款语言模型。导入时应用会保存一份副本，因此手机上要为副本留出空间。

表中的链接指向固定版本的发布页。应用会核对文件长度和内容摘要。即便模型名称相同，换了量化方式或文件版本也可能无法导入。完整校验值见 [ModelStore.java](../android/src/cn/local/codebook/ModelStore.java)。

| 类型 | 文件与下载页 | 字节数 | 内容摘要前 12 位 |
|---|---|---:|---|
| 对话 | [`MiniCPM5-2B-Q4_K_M.gguf`](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/blob/8ad02b786ab81e33d465e1c80562640c55ab2877/MiniCPM5-2B-Q4_K_M.gguf) | 1,561,318,368 | `ec2d58016400` |
| 对话 | [`LFM3-1.7B-Q4_K_M.gguf`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-Q4_K_M.gguf) | 1,099,627,808 | `3793e1e6e226` |
| 对话 | [`Qwen3.5-0.8B-Q4_0.gguf`](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/blob/1c0b5292de5ccd62235595d1557c0d70d46c3d9d/Qwen3.5-0.8B-Q4_0.gguf) | 563,036,064 | `57d1997790d1` |
| 对话 | [`Qwen3.5-4B-Q4_K_M.gguf`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf) | 2,740,937,888 | `00fe7986ff5f` |
| 对话 | [`Qwen3.5-9B-Q4_K_M.gguf`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf) | 5,680,522,464 | `03b74727a860` |
| 对话 | [`gemma-4-E4B-it-Q4_K_M.gguf`](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q4_K_M.gguf) | 4,977,171,584 | `85a896a04755` |
| 对话 | [`K2-Horizon-7B-Q4_K_M.gguf`](https://huggingface.co/IFM/K2-Horizon-7B-GGUF/blob/d263b697e5b882110bba9f7213107e8c2368ef34/K2-Horizon-7B-Q4_K_M.gguf) | 5,592,217,984 | `eb89c15a0ae9` |
| 图片识别 | [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/mmproj-F16.gguf) | 672,423,616 | `cd88edcf8d03` |

## 思考设置

「思考模式」默认关闭。下表列出七份模型文件内置对话模板中的生成标记。开启思考后，应用会使用所选模型的标记。带图片的提问也会使用千问的思考开关。

| 模型 | 启用方式 | 模型原生强度 |
|---|---|---|
| `MiniCPM5-2B`、三款 `Qwen3.5` | 助手消息以 `<think>\n` 开始 | 开关 |
| `LFM3-1.7B` | 助手消息以 `<think>` 开始，末尾不加换行 | 开关 |
| `Gemma-4-E4B-it` | 系统消息中加入 `<\|think\|>`，模型可以用 `<\|channel>thought` 开始思考 | 开关，模型也可以直接回答 |
| `K2-Horizon-7B` | `reasoning_effort` 选择助手消息的起始标记 | 低 `low` 对应 `<ifm\|think_faster>`，中 `medium` 对应 `<ifm\|think_fast>`，高 `high` 对应 `<ifm\|think>` |

表中的 `\n` 表示换行。只有选择 `K2-Horizon-7B` 并开启思考时，界面才会显示「模型原生思考强度」，初始值为高。

「思考上限」限制模型在思考阶段可以使用的词元数，包含模型生成的格式标记。初始值为 2,048。模型可以提前结束思考。如果思考接近上限，推理进程就会在剩余位置写入对应模板的结束标记和换行，再开始生成正文。

正文上限可以设为 512、1,024、2,048 或 4,096 个词元。应用会从窗口中预留正文和已开启的思考额度，留给输入的空间必须大于零。模型分词后如果发现输入超长，应用会提示实际用量。

| 思考上限（词元） | 最小可选窗口（词元） | 在这个窗口内允许的最大正文上限（词元） |
|---:|---:|---:|
| 2,048 | 4,096 | 1,024 |
| 4,096 | 8,192 | 2,048 |
| 8,192 | 16,384 | 4,096 |

## 图片问答

看图需要同时导入 `Qwen3.5-4B-Q4_K_M.gguf` 和 `mmproj-F16.gguf`。应用会按内容识别视觉组件，导入后使用的内部文件名为 `mmproj-Qwen3.5-4B-F16.gguf`。点「图片」可以按顺序添加一至三张图。应用会按照片方向旋转原图，长边最多保留 1,024 个像素。识别密集小字时可以先裁剪需要阅读的区域。

模型只读取本轮附图和本轮问题。历史会保留文字和图片数量。追问如果涉及原图细节，请重新附图。纯文字追问会重用已有的对话内容。

## 许可

模型和视觉组件由各自的发布者提供。使用前请阅读下载页及原模型的许可条款，尤其是 [Liquid AI 模型许可](../android/assets/license-lfm3.txt)。项目的源码许可不覆盖这些权重。
