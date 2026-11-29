# SparkFuse · PyTorch → CUDA 子图编译器

SparkFuse 读取 `torch.export` 导出的推理图，为可融合的子图生成 CUDA C++，其余算子仍由 PyTorch 执行。以四层 BERT 为例：每层的 Q、K、V 读取同一个输入。共享一次激活量化、把三组权重按列拼好后，每层只需一次 INT8 矩阵乘法，仍分别返回 Q、K、V。

在 **NVIDIA DGX Spark（GB10）** 上，四层 BERT 一次完整前向的 GPU 内核启动从 **233 次降到 64 次**。两组权重下，普通前向与 CUDA Graph 热回放的全部留出输出均与量化 eager 逐字节一致。

![四层 BERT 的 QKV 融合：输入与打包权重的矩阵形状、三路写回，以及 DGX Spark 上四种实现的 GPU 启动数和打包后的设备时间。](assets/qkv-fusion.svg)

## 在 CPU 上看见编译结果

[ResidualNorm](examples/graphs.py) 做两步计算：`r = x + skip`，`y = rms_norm(r, weight)`。只改模型的 `return`，生成的 CUDA 就会不同：

```cuda
// return y
out0[pos] = v10;

// return y, r
out0[pos] = v10;
out1[pos] = held[j/128];
```

两种写法都要计算 `r`。只返回 `y` 时，残差可以留在线程的局部缓存；调用方也要 `r` 时，编译器必须为它保留输出指针，并写回显存。

在 Linux 上，从仓库根目录运行以下命令（Python 3.12，无需 CUDA）：

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install .
python -m examples.residual_return
```

[示例](examples/residual_return.py) 实际执行 `torch.export → lower → generate`，打印两次导出的返回值与写回语句。生成的 CUDA 源文件是 `build/residual/normalized.cu` 和 `build/residual/with_residual.cu`；这条路径不执行 CUDA。

两条路径都从 `torch.export` 的导出图开始：CPU 示例用 `lower → generate` 生成 ResidualNorm 的 CUDA 源码；GB10 上的四层 BERT 则由 [`partition_export`](sparkfuse/partition.py) 应用输入量化与 QKV 投影的专用融合规则，实测的是改写后整张图的一次前向。

## 在 DGX Spark 上，少掉的 169 次启动来自哪里？

负载固定为四个不同的 `BertLayer`：batch **1**，序列长度 **33**，hidden **768**，12 个注意力头。只量化 Q/K/V；注意力计算和 FFN 仍走 PyTorch。权重由两个固定种子生成，无需下载预训练模型。

| 权重种子 | 方案 | GPU 启动数 | Graph 热回放 (μs) | 普通前向同步 (μs) |
|---:|:---|---:|---:|---:|
| 1981121 | eager | 233 | 651.14 | 1367.80 |
| 1981121 | independent | 88 | 442.11 | 970.40 |
| 1981121 | shared | 72 | 422.67 | 841.38 |
| 1981121 | packed | 64 | 392.28 | 775.88 |
| 1993243 | eager | 233 | 663.78 | 1764.27 |
| 1993243 | independent | 88 | 452.96 | 1143.40 |
| 1993243 | shared | 72 | 433.25 | 1006.26 |
| 1993243 | packed | 64 | 403.37 | 914.33 |

1. **233 → 88：先融合各分支内部的算子。** 四层仍做 12 次 INT8 GEMM。对照 GPU 内核名称与计数，逐元素运算、归约、舍入和复制等合计少了 169 次；新增 12 次输入量化和 12 次投影后处理，净减 **145 次**。通用复制内核不能仅凭名字归因到某一条类型转换。
2. **88 → 72：三路共享输入。** 每层只量化一次输入，输出端用一个内核处理三路缩放、偏置和类型转换。量化和后处理各从 12 次降到 4 次，合计少 **16 次**。
3. **72 → 64：再打包权重。** 三个 `768 × 768` 的冻结权重沿输出列拼成 `768 × 2304`，交给 `aten._int_mm`。四层的 INT8 GEMM 从 12 次降到 4 次，少 **8 次**。最后的缩放和偏置在 FP32 下完成，再分别写回 BF16。

**三个指标分开测。** 启动数来自 Kineto 对一次普通前向的 GPU kernel 计数。Graph 列用 CUDA event 测热回放，每组覆盖 12 次前向再取均值；普通前向列用主机时钟测到 GPU 同步完成，包含 Python 调度与输出分配。两列均取七个乱序窗口的中位数，不含导出、编译、权重打包、捕获或 profiler。启动数之比不能当作延迟加速比。

**计时前先验输出。** 每组权重使用八个留出请求，每个请求返回四层各自的隐藏状态和注意力概率，共八个张量。普通前向和 Graph 回放都校验形状、类型、布局及每个字节；另对首尾两个请求逐层做 CPU INT32 对照，两组共 48 次。这里验证的是编译前后是否等价，不衡量 INT8 相对浮点模型的任务精度。

## 复现实测

在 DGX Spark 上另建 Python 3.12 环境。实测使用 CUDA Toolkit 13.0（含 `nvcc` 和开发头文件）、可供 profiler 使用的 CUPTI、C++ 编译器、PyTorch 2.13.0+cu130 与 Transformers 4.51.3。从仓库根目录运行：

```bash
python3 -m venv .venv && source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.13.0
python -m pip install '.[benchmark]'
python -m tools.stacked_bert_panel
```

最后一条命令完成导出、编译、正确性验证和计时，将新结果写到 `build/stacked-bert-gb10.json`。也可以在已安装项目的 CPU 环境重算上表（只读[随仓 GB10 记录](reports/stacked-bert-gb10.json)，不重新跑分）：

```bash
python -m tools.stacked_bert_panel --table reports/stacked-bert-gb10.json
```

**适用边界。** [图分区器](sparkfuse/partition.py) 按数据依赖、形状、类型和布局匹配，不按模型名套模板。输入与量化尺度兼容才能共享；中间累加值如有外部读者，就不能被打包后的 GEMM 吞掉。未匹配的部分交回 PyTorch，已匹配的 CUDA 编译或执行失败会报错。上述结果限于静态形状、冻结权重的推理。

<details>
<summary>English overview</summary>

SparkFuse generates CUDA C++ for supported regions of a `torch.export` inference graph. On Linux CPU, run `python -m examples.residual_return` to see why returning a residual adds a device store. On DGX Spark, `python -m tools.stacked_bert_panel` compares four implementations of W8A8 Q/K/V projection across four BERT layers; attention and the feed-forward network stay in PyTorch. Kernel launches per forward fell from 233 to 64. The packed path took 392.28 and 403.37 μs per forward in warm CUDA Graph replay for the two weight seeds. All eight outputs per held-out request matched quantized eager byte for byte.

</details>
