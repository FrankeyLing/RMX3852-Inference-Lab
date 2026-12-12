# Third-party components

The [project license](LICENSE) covers original contributions by FrankeyLing. Upstream code retains the notices and license terms linked below.

## Source included in this repository

- [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa) by the ggml authors. The source subset in [native/attention/ggml](native/attention/ggml/) and the [session headers](native/session/include/) retain the [upstream license](native/attention/LICENSE.llama.cpp.txt). The local scheduler changes in `ggml-backend.cpp` connect the sparse and two-device paths. The repository includes version definitions for the pinned build and minor header comment edits.
- [Khronos OpenCL headers v2024.10.24](https://github.com/KhronosGroup/OpenCL-Headers/tree/v2024.10.24) by The Khronos Group Inc. The three headers in [native/attention/CL](native/attention/CL/) retain their original notices and [Apache License 2.0](native/attention/CL/LICENSE.txt).

## Dependencies acquired separately

The [runtime preparation script](tools/runtime.py) checks the pinned [Snapdragon archive](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) before extracting the selected libraries and upstream license. The application build packages eight upstream libraries, the locally built scheduler and the session process. The source repository contains no compiled runtime libraries or application packages.

The [model list](docs/models.md) links to specific upstream revisions. The repository contains no model weights. Each model and vision component is subject to its own terms. Local application assets include copies of the [ggml license](android/assets/llama-license.txt), [Apache License 2.0](android/assets/Apache-2.0.txt) and [Liquid model license](android/assets/license-lfm3.txt).

For binary redistribution, review the notices for the exact runtime and toolchain used, including [llama.cpp dependencies](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa/vendor) and the Android toolchain's `toolchains/llvm/prebuilt/windows-x86_64/NOTICE` for the statically linked C++ runtime.
