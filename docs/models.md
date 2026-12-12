# 模型与视觉组件

安装后先在顶部选择「离线编程」或「通识问答」。下载对应行的文件，点「选择模型文件」导入。添加其他模型时，可在「本地模型」中点「导入其他本地模型」。每次只加载一款语言模型。导入时应用会保存一份副本，因此手机上要为副本留出空间。

表中的链接指向固定版本的发布页。应用会核对文件长度和内容摘要。即便模型名称相同，换了量化方式或文件版本也可能无法导入。完整校验值见 [ModelStore.java](../android/src/cn/local/codebook/ModelStore.java)。

| 用途 | 文件与下载页 | 字节数 | 内容摘要前 12 位 |
|---|---|---:|---|
| 离线编程 | [`MiniCPM5-2B-Q4_K_M.gguf`](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/blob/8ad02b786ab81e33d465e1c80562640c55ab2877/MiniCPM5-2B-Q4_K_M.gguf) | 1,561,318,368 | `ec2d58016400` |
| 离线编程 | [`LFM3-1.7B-Q4_K_M.gguf`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-Q4_K_M.gguf) | 1,099,627,808 | `3793e1e6e226` |
| 离线编程 | [`Qwen3.5-0.8B-Q4_0.gguf`](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/blob/1c0b5292de5ccd62235595d1557c0d70d46c3d9d/Qwen3.5-0.8B-Q4_0.gguf) | 563,036,064 | `57d1997790d1` |
| 通识问答 | [`Qwen3.5-4B-Q4_K_M.gguf`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf) | 2,740,937,888 | `00fe7986ff5f` |
| 通识问答 | [`Qwen3.5-9B-Q4_K_M.gguf`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf) | 5,680,522,464 | `03b74727a860` |
| 通识问答 | [`gemma-4-E4B-it-Q4_K_M.gguf`](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q4_K_M.gguf) | 4,977,171,584 | `85a896a04755` |
| 通识问答 | [`K2-Horizon-7B-Q4_K_M.gguf`](https://huggingface.co/IFM/K2-Horizon-7B-GGUF/blob/d263b697e5b882110bba9f7213107e8c2368ef34/K2-Horizon-7B-Q4_K_M.gguf) | 5,592,217,984 | `eb89c15a0ae9` |
| 图片识别 | [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/mmproj-F16.gguf) | 672,423,616 | `cd88edcf8d03` |

## 图片问答

看图需要同时导入 `Qwen3.5-4B-Q4_K_M.gguf` 和 `mmproj-F16.gguf`。应用会按内容识别视觉组件，导入后使用的内部文件名为 `mmproj-Qwen3.5-4B-F16.gguf`。点「图片」可以按顺序添加一至三张图。应用会按照片方向旋转原图，长边最多保留 1,024 个像素。识别密集小字时可以先裁剪需要阅读的区域。

模型只读取本轮附图和本轮问题。历史会保留文字和图片数量。追问如果涉及原图细节，请重新附图。纯文字追问会重用已有的对话内容。

## 许可

模型和视觉组件由各自的发布者提供。使用前请阅读下载页及原模型的许可条款，尤其是 [Liquid AI 模型许可](../android/assets/license-lfm3.txt)。项目的源码许可不覆盖这些权重。
