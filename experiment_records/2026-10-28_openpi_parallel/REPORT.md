# OpenPI 1～7 卡与本地仿真联合调度

日期：2026-10-28。

已在 `benchmark_openpi.py` 增加托管模式，用 `--gpu-count 1..7` 或 `--gpu-ids` 选择模型主机的 GPU。支持模型服务位于本机，或通过 SSH 在远端运行；仿真始终在本机执行，范围限定为本项目注册场景。

## 实现

- `tasktol/benchmark/openpi_services.py`：按卡启动独立 OpenPI 模型副本，设置 GPU 可见性，管理端口、SSH 转发、实例身份和心跳，回收所属进程组。
- `tasktol/benchmark/openpi_parallel.py`：固定实验清单、按 episode 动态分发、本地进程隔离、推理预热、超时、基础设施错误重试、断点续跑、文件锁及结果汇总。
- `tasktol/benchmark/openpi_runner.py`：将已有 episode 构建与执行代码提取为 `run_openpi_episode`，原串行和新并行入口共同使用。未复制 physics/controller/rollout loop。
- 本项目客户端：增加可选的连接、请求超时和按 episode/推理序号确定的采样 seed。
- 同级 OpenPI：增加托管实例 token、监听地址和 TaskTol 采样协议 v1。每个请求用指定 seed 生成初始噪声并传入现有 `Policy.infer(noise=...)`。无 seed 的旧请求继续按原逻辑执行。

默认运行 `policy/off/full30` 三组。总控先冻结任务、seed、指令、环境随机化和采样 seed，再进行分发。改动 GPU 数量或客户端并发数不改变实验清单。TSR 选项只用于两个容差组，off 自动关闭。

每卡默认一个本地仿真进程，`--clients-per-gpu` 可以增加交错执行数量。本版本每个 episode 使用独立进程，完成后释放场景与渲染资源，再领取下一条任务。

服务意外退出时停止本轮调度、保存结果并回收所拥有的实例；修复后续跑。不会自动重启崩溃的模型服务，也不会查杀机器上的其他服务。

## 验证

最终新增调度测试 **28 passed**，OpenPI 服务端/协议/策略变换测试 **30 passed**。日志为本目录的 `scheduler_tests.log` 和 `server_tests.log`。

- 新增调度回归覆盖 1～7 卡参数、跨并发度计划一致性、模型采样序列、任务范围限制、SSH 命令转义、stdin EOF 清理、无响应推理超时、模型服务退出和基础设施错误记录。
- 双实例及七实例端到端测试均使用真实 OpenPI WebSocket handler 与轻量测试策略，启动全部实例并预热，通过现有正式 MuJoCo 后端执行三种容差条件。注入一次 worker 退出后验证重试，所有模型进程最终退出。
- 相同 episode 在不同服务上推理时，三种条件收到相同初始噪声；请求插入顺序不会改变采样。
- 验证双卡实验改为单卡部分续跑，仅重做标记失败的 episode，其余 episode 结果路径保持不变。全部完成后的续跑不加载模型。
- 原客户端、串行 OpenPI、CLI 和容差接入测试 51 项通过。
- 共享后端、工作空间边界、阶段切换、TSR 和控制回归 182 项通过。
- 新模块的静态检查、`compileall` 和两个仓库的 diff whitespace 检查通过。

当前数据集 CLI dry-run 已生成：

- 训练 suite：25 个任务 × 3 次 × 3 组 = 225 个 episode。
- 工作空间边界 suite：22 个任务 × 3 次 × 3 组 = 198 个 episode。

计划保存在 `analysis_results/openpi_parallel_20261028/`。这些预检不会启动真实 GPU 模型。

实际测试没有占用七张 GPU 加载真实 checkpoint，也没有连接用户远端 SSH 主机；尚无真实多卡吞吐、显存或远端链路性能结果。七实例测试验证的是服务进程、通信和调度上限。

完整使用命令见 `docs/openpi_parallel_zh.md`。`cmd_linux.txt` 保持操作快捷方式的精简内容。
