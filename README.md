# nano-vLLM FairQueue

一个基于 [nano-vLLM 调度器](UPSTREAM.md) 的离线实验。长提示词不断到达时，正在输出的回答会停多久？提前给每个请求留够 KV 块，首个 token 又会晚多少？

[调度策略](scheduler.py) · [前缀共享](block_manager.py) · [回放与指标](replay.py) · [完整输入和五种策略结果](results/replay.json)

## 先看一条请求

一个 8 token 的提示词在第 1 轮结束时开始输出。随后每轮到达一个 64 token 的请求，共 9 个，每个只生成 1 个 token。每轮最多处理 32 个 token。

| 队列策略 | 首次输出 | 第二次输出 | 中间发生了什么 |
| --- | ---: | ---: | --- |
| 上游预填充优先 | 1 | 20 | 9 个提示词各占 2 轮 |
| FairQueue | 1 | 4 | 连续 2 轮预填充后为解码留出一轮 |

这个例子只有一条活跃的解码流。多条流还需轮换，单个请求的输出间隔可能超过 3 轮。[对应测试](tests/test_queue.py)

## 三组回放

| 负载 | 策略 | 首 token P95 | 输出间隔 P95 | 最大间隔 | 抢占次数 | 总轮数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 长提示词持续到达 | 上游 | 24 | 46 | 49 | 0 | 98 |
| 同上 | 仅轮换 | 24 | 33 | 49 | 0 | 104 |
| 同上 | FairQueue | 47 | 12 | 14 | 0 | 98 |
| 12 块缓存 | 上游 | 21 | 4 | 14 | 5 | 35 |
| 同上 | FairQueue | 27 | 1 | 2 | 0 | 38 |
| 两组共享前缀 | 上游 | 2 | 13 | 17 | 9 | 40 |
| 同上 | 按请求独立预留 | 38 | 2 | 2 | 0 | 54 |
| 同上 | FairQueue | 25 | 2 | 2 | 0 | 41 |

**流式连续性有代价。** 长提示词场景里首 token 等待接近翻倍。缓存紧张时，处理的 token 从 293 个降到 216 个，但更保守的准入让总轮数增加了 3 轮。共享前缀场景中，按物理块去重能收回部分并发空间。

每轮只运行一次预填充或解码，两者都计 1 轮。首 token 时间从请求到达算起，每个请求贡献一个值。输出间隔汇总所有流内相邻 token 的时间差，较长回答贡献更多样本。分位数采用最近秩法。输出为合成 token，使用固定长度，不推断 GPU 延迟或吞吐量。

## 如何分配缓存

- 让已服务的解码请求回到队尾。有活跃流时，连续两次预填充后优先执行解码。
- 准入时按 `ceil((prompt + max_output − 1) / block_size)` 预留最坏情况。最后采样的 token 无需再进模型。部分预填充始终位于等待队首，完成前不会接纳后续请求。
- 在同一缓存域内，只对有引用的相同前缀块抵扣预算。空闲列表中的命中仍要占用物理块。已接纳流的预算总和减去重复引用，即为它们需要的唯一块数上限。
- 每轮核对请求归属、批次上限、引用计数与空闲块集合。测试还覆盖 100 组固定种子的随机到达轨迹。策略保留 FIFO 准入，仍可能出现队首阻塞。

## 复现

Python 3.9+，只需标准库。使用常规解释器运行，避免用 `-O` 跳过状态断言。

```bash
python -m unittest discover -s tests -v
python replay.py > local.json
diff results/replay.json local.json
```

自定义负载可直接查看每次输出的轮次。

```python
from replay import Request, FairQueue, replay

trace = [Request(0, 8, 10)] + [Request(t, 64, 1) for t in range(1, 10)]
print(replay(trace, policy=FairQueue)["times"][0])
```

## 基线和上游逐轮一致吗？

[差分测试](compare_upstream.py) 从本地上游检出目录读取四个源码文件，核对固定版本摘要后，原样载入调度器、请求和块管理器。用相同配置对象代替依赖模型环境的配置加载，跳过 GPU 初始化。两边在同一轮到达相同的请求，使用相同的合成输出。上游没有租户字段，测试将不同租户映射为不同的前缀 token，两边都做相同映射。

对照三组公开轨迹和另 100 组随机轨迹，逐轮检查阶段、请求顺序、调度量、缓存长度、块表、空闲队列和引用计数。[本次记录](results/differential.json)中未发现差异。这里只验证保留的上游基线，FairQueue 的行为变化见上表。

可选验证需要 Python 3.10+、NumPy、xxhash 和 [指定上游版本](UPSTREAM.md)。本机使用 Python 3.13、NumPy 2.3.5 和 xxhash 4.1.0。

```bash
python -m pip install numpy xxhash
git clone https://github.com/GeeeekExplorer/nano-vllm.git ../nano-reference
git -C ../nano-reference checkout --detach bb823b3e06983d71485a8e1f23715ebd87d98ef8
python compare_upstream.py ../nano-reference
```
