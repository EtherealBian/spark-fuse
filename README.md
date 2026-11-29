# SparkFuse · 从 torch.export 到 CUDA

SparkFuse 为静态推理子图生成 CUDA C++。先在 CPU 上改一行 `return`，看它怎样改变 CUDA 的写回；再在 DGX Spark 上看四层 BERT 的 Q、K、V 从三次独立投影合成一次矩阵乘法。注意力和前馈网络保留 PyTorch 实现。

## 在 CPU 上看见 `return` 的代价

以下命令从仓库根目录运行。Linux、Python 3.12；CPU 路径不需要 GPU、CUDA 或 Transformers。在独立虚拟环境安装 CPU 版 PyTorch 和本项目：

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install .
```

```bash
python -m examples.residual_return
```

[ResidualNorm](examples/graphs.py) 先算 `r = x + skip`，再算 `y = rms_norm(r, …)`。示例只切换同一模型的返回值，两次实际执行 `torch.export.export → lower → generate`。打开 `build/residual/` 下生成的 `.cu`，对照循环末尾的写回：

```cuda
// return y         → normalized.cu
out0[pos] = v10;

// return y, r      → with_residual.cu
out0[pos] = v10;
out1[pos] = held[j/128];
```

两种写法都要计算 `r`。只返回 `y` 时，残差留在线程的局部缓存 `held`，无需写回显存；调用方也要 `r` 时，内核签名多出 `float* __restrict__ out1`，还要把残差写进去。CPU 示例检查这个区别，不声称在 CPU 上执行了 CUDA。

## 在 DGX Spark 上复现四层 BERT

在 GB10 的独立 Python 3.12 环境安装 CUDA 版 PyTorch 及 benchmark 依赖。需要 CUDA 13.0 Toolkit（含 nvcc、开发头文件）、C++ 编译器和可用于 PyTorch profiler 的 CUPTI：

```bash
python3 -m venv .venv && source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.13.0
python -m pip install '.[benchmark]'
```

```bash
python -m tools.stacked_bert_panel
```

程序生成两组固定随机权重，无需下载模型。每组是四个不同的 `BertLayer`：batch 1、33 tokens、hidden 768、12 个注意力头、FFN 3072，无 dropout 或 mask。仅 Q/K/V 权重和激活为有符号 INT8，累加用 INT32，缩放及偏置用 FP32，输出回到 BF16。第一层输入带残差。

**先验数值，再计时。** 每组有八个独立留出请求。每次返回四层各自的隐藏状态和注意力概率，共八个张量。普通前向和 Graph 回放都与同组量化 eager 逐字节比较，并检查 dtype、形状和布局；任一不匹配即终止。首尾两个请求再逐层核对 Q/K/V 的 CPU INT32 乘积和缩放后的输出，每组 24 次。这里验的是编译保真度，不是量化相对浮点模型的任务精度。

### GB10 实测：一次完整前向

NVIDIA GB10，CUDA 13.0，PyTorch 2.13.0+cu130，Transformers 4.51.3。下表每一行均为同一输入、同一组权重的观测。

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

- **启动数**：Kineto 单独采集一次普通前向，按 GPU kernel 区间计数；不数 FX 节点或 CPU API 调用。
- **Graph 热回放**：CUDA event 测设备时间。每张图展开三次完整前向，预热后每对 event 包含四次回放，总时间除以 12。
- **普通前向同步**：主机时钟从调用前到 `torch.cuda.synchronize()` 返回，包括 Python 调度、输出分配和等 GPU 完成。两类延迟均不含导出、编译、权重打包、Graph 捕获或 profiler。每个种子打乱四种方案的顺序跑七个窗口；表中为窗口中位数的中位数（每窗口七组设备计时、十五次普通前向）。

**233 → 88 → 72 → 64，分别省在哪里？** 对照每种方案的 GPU kernel 名和次数，两组种子都呈现同一个阶梯：

1. **eager → independent（少 145 次）**：每个 Q/K/V 仍单独做 INT8 GEMM，合计仍为 12 次。减少的是量化和投影尾部的碎算子：原有的逐元素算术、`abs`、最大值归约、截断、舍入和复制/转换等共减少 169 次；新增 11 次激活量化、1 次带残差量化、12 次单分支投影尾部，共 24 次。`169 − 24 = 145`。通用 copy 内核的名字不能唯一对应到某一个 FX cast。
2. **independent → shared（少 16 次）**：每层三个分支复用同一份输入量化结果，量化启动 12 → 4；三个分支的缩放、加偏置和窄化合为一个尾部内核，尾部启动也从 12 → 4。INT8 GEMM 仍为 12 次。
3. **shared → packed（少 8 次）**：把每层三个冻结权重按输出列拼接，调用一次 `aten._int_mm`；GPU 记录中 INT8 CUTLASS GEMM 从 12 → 4。打包尾部仍启动 4 次。`233 / 64` 是启动次数之比，不能拿来当延迟加速倍数。

新结果写到 `build/stacked-bert-gb10.json`，不覆盖[随仓实测记录](reports/stacked-bert-gb10.json)。在 CPU 上运行 `python -m tools.stacked_bert_panel --table reports/stacked-bert-gb10.json` 即可从 GPU 计数和窗口样本重算上表。记录附命令、工具链版本、源码摘要和正确性统计；历史提交 `5178940` 的 `ordinary.profiles` 可用于核对上述启动数变化。

### 融合边界

编译器按导出图的数据依赖、类型和布局匹配，不看模型名。只有量化公式、输入和尺度兼容才共享；若累加器还被外部读取，就保留独立 GEMM。未命中的运算由 PyTorch 执行；已生成的 CUDA 编译或启动失败则直接报错。该结果限于静态形状、冻结权重和上述输入长度，不代表训练、动态批次或完整模型服务的性能。
