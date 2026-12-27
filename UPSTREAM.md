# 代码来源与可比范围

基础版本为 [GeeeekExplorer/nano-vllm · bb823b3](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm)，保留 [MIT 许可证](LICENSE)及 Xingkai Yu 的版权声明。

| 上游文件 | 本仓库的改动 |
| --- | --- |
| engine/scheduler.py | [scheduler.py](scheduler.py) 保留预填充优先、分块预填充、抢占和回收逻辑。提取策略接口，增加配置检查、统计和 FairQueue 子类。 |
| engine/block_manager.py | [block_manager.py](block_manager.py) 保留块分配与引用计数。提取前缀占用统计，区分活跃块与空闲缓存。用带命名空间的完整 token 元组替换 xxhash 和 NumPy。 |
| engine/sequence.py、sampling_params.py | [sequence.py](sequence.py) 与 [sampling_params.py](sampling_params.py) 支持按实例配置块大小与缓存域，裁去进程间序列化，兼容 Python 3.9。 |

所有策略使用相同的回放器、前缀键和准入前的请求长度校验。upstream 行保留原有队列策略，运行环境已经改为 CPU 离线回放。完整前缀键便于核对共享行为，长序列会有较高的时间和空间开销。这里不包含模型执行器、GPU 内核或服务端。
