# OpenPI 多卡仿真评测

`benchmark_openpi.py` 支持 1～7 张 GPU：每卡一份相同模型，本地仿真进程动态领取 episode。适用范围是本项目注册的训练、工作空间边界、未见物体和单任务仿真场景。

本地仿真始终通过现有 `run_openpi_episode`、`BenchmarkRunner`、`MuJoCoVLABenchmarkEnvironment` 和共享执行后端运行，控制频率、物理步进、阶段判断、EMA、TSR 和 evaluator 没有另写一套。

## 本机模型服务

在本项目根目录运行，替换 checkpoint 路径：

```bash
uv run python benchmark_openpi.py --all-training-tasks \
  --gpu-count 4 \
  --server-openpi-root /media/czl/sata/franka_my_code/openpi \
  --policy-config pi05_tasktol_mix20_4xloss_7gpu_9k \
  --checkpoint /absolute/path/to/checkpoint/9000 \
  --asset-id caozilin/franka_nominal80_tolerance20 \
  --dataset-root datasets/franka_nominal80_tolerance20 \
  --episodes-per-task 3 --seed 19 \
  --tolerance-correction ema-tsr
```

`--gpu-count N` 选择模型主机的 GPU `0..N-1`；也可以改为 `--gpu-ids 0 2 4`。两者只能选一个，最多七张卡。程序会核对模型主机的 `nvidia-smi` 设备列表，所选卡缺失时停止。

默认每卡一个本地仿真进程。`--clients-per-gpu 2` 可在 CPU 物理计算与 GPU 推理之间交错执行，进程总上限由两者乘积决定。每个服务仍串行处理自己的推理请求。

## 远端模型服务、本地仿真

使用已配置免交互认证的 SSH 别名。OpenPI 项目和 checkpoint 路径均属于远端，数据集和结果路径属于本机：

```bash
uv run python benchmark_openpi.py --all-workspace-boundary-tasks \
  --gpu-count 7 --clients-per-gpu 1 \
  --server-host gpu-server \
  --server-openpi-root /absolute/remote/path/openpi \
  --server-uv /absolute/remote/path/to/uv \
  --policy-config pi05_tasktol_mix20_4xloss_7gpu_9k \
  --checkpoint /absolute/remote/path/checkpoint/9000 \
  --asset-id caozilin/franka_nominal80_tolerance20 \
  --dataset-root datasets/franka_nominal80_tolerance20 \
  --episodes-per-task 3 --seed 19 \
  --tolerance-correction ema-tsr
```

远端须包含本次更新后的 `scripts/serve_policy.py` 和 `src/openpi/serving/websocket_policy_server.py`，环境已准备好。服务通过 `uv run --no-sync` 启动。总控不会安装远端依赖或上传模型。

模型只监听远端 `127.0.0.1`，通过 SSH 隧道连接。本机转发端口默认从 18000 开始，远端服务端口默认从 8000 开始；分别用 `--local-port-base` 和 `--port` 修改。每卡端口按所选 GPU 的顺序递增，与 GPU 实际编号无关。

## 三组实验与复现

托管模式默认依次生成 `policy / off / full30` 三组任务，可用 `--tolerances policy off full30` 显式指定，或用原有 `--tolerance policy` 只运行一组。

- `policy`：模型输出六维容差，默认阶段内 EMA，α=0.25。
- `off`：严格约束，忽略预测容差。
- `full30`：Pre/Post 的 Rx、Ry、Rz 全开，六个方向均为 30°；忽略模型容差。

Grasp/Release 保持严格。指定 `--tolerance-correction ema-tsr` 时只在两个容差组启用 TSR；off 组自动关闭修正。省略时使用默认 EMA。

总控先固定全部任务、seed、指令、环境随机化计划和模型采样 seed，再分发 episode。随机化比例按完整的任务 episode 列表计算，分片和重试不会重新计算。每次推理的初始噪声由 episode sampling seed 与推理序号确定，三组共享相同序列，避免由服务请求顺序决定采样。数值仍可能受 GPU 型号和底层计算实现影响。

训练集内诊断可指定 `--seed-plan seeds.json`，文件为任务目录名到整数 seed 列表的 JSON 映射，例如 `{"press_button": [1, 2, 7]}`。映射必须恰好覆盖所选任务，每个列表长度等于 `--episodes-per-task`，同任务内不能重复；指定后不会再派生额外随机 seed。seed 是否真的属于训练集需由实验清单核验，调度器不把任意整数自动视为训练样本。

## 预检、续跑与退出

在同一命令后添加 `--dry-run`，只写出 `plan.json` 和 `suite.json`，不连接 SSH、不检查 GPU、不启动服务或仿真。

统一视频入口的目录菜单隐藏零 rollout 的预检目录及尚未提交完整视频的任务组；首条完整结果提交后自动显示。不删除磁盘上的计划、记录或视频。

正式运行时会启动全部模型实例，检查握手中的模型与实例身份，并让每个实例完成一次推理预热。服务端不支持本项目采样协议、模型输出不满足所选组要求或端口被占用时，会停止并清理本次启动的实例。

SSH 转发端口可能先于远端模型就绪。启动探测遇到连接拒绝、超时或尚无有效 HTTP 升级响应时，会在原启动时限内继续等待；模型身份、所有权和采样协议不匹配仍立即报错。

远端服务单次就绪握手允许5秒，以覆盖高延迟SSH链路的多次往返；本机探测仍为0.3秒。模型加载与预热的总启动时限不变。

中断后保留原命令的模型、任务、seed 和实验参数，再加：

```bash
--resume /absolute/path/to/benchmark_results/openpi_parallel_...
```

可以更改显卡数量、每卡客户端数量、端口及超时设置。改变实验内容会因 plan 指纹不一致而拒绝续跑。已完成 episode 直接复用，未完成或基础设施失败的 episode 重新领取。`--retries` 默认 1，只重试进程异常和通信等执行错误；任务失败、碰撞或模拟步数超时属于有效评测结果，不作为基础设施错误重试。

模型服务意外退出时终止本轮调度并保留结果，修复服务问题后使用 `--resume`。本版本不自动重启崩溃的模型实例。

超时参数分别是 `--server-startup-timeout`（加载与预热总时限，默认 900 秒）、`--request-timeout`（单次推理，默认 180 秒）、`--episode-timeout`（单个 episode 的实际墙钟时间，默认 1800 秒）。`--max-steps` 仍然控制模拟步数。

设置有限推理超时时，客户端保留 WebSocket keepalive，但不使用独立的 Pong 超时；单次推理仍由 `--request-timeout` 限制。这避免服务端首次同步 JIT 编译阻塞心跳响应时，被默认20秒心跳期限提前断开。连接握手和总启动时限仍然有效。

Ctrl+C 或 SIGTERM 会停止本地 worker 及其编码器、关闭 SSH 隧道，并回收本次启动的模型进程组。远端 guard 在 stdin 断开或 30 秒无心跳时回收模型；不会按名字查杀其他服务。

每卡默认设置 JAX 显存比例为 0.75、关闭预分配，可用 `--gpu-memory-fraction` 修改。仿真 worker 的 CPU 数学库线程限制为 1，模型 GPU 选择与本机渲染设备相互独立。

## 输出

所有结果放在一个实验目录中：

```text
plan.json                         不随调度改变的实验清单
suite.json                        总进度、各组/各任务指标、episode 路径
services/gpu_<id>_<run_id>.log     本地或 SSH 模型服务日志
warmup/<run_id>/<gpu>/            各服务预热结果
jobs/<mode>/<task>/<episode>/
  result.json                     已提交的 episode 结果
  attempt_0001/worker.log          本次尝试日志
  attempt_0001/episode/            正式后端生成的视频与 rollout
```

后续尝试使用新目录，保留失败现场。父进程负责写总进度，worker 仅写各自结果；文件锁阻止两个总控同时操作同一实验目录。

## 查看视频

同一个数据查看器可以直接只读浏览并行结果，不需要转存视频。把扫描目录设为此次输出根目录：

```bash
uv run python view_dataset.py --benchmark-root /path/to/parallel/results --port 8767
```

页面按实验和 `off / policy-predicted / full-30deg` 分组；只展示已提交且视频与 rollout 文件齐全的 episode，基础设施失败的尝试不算完成结果。新 episode 完成后刷新页面即可看到。

## 旧真机 Franka checkpoint 的跨域测评

`pi05_franka_lora/franka_lora_v2/20000` 使用旧真机数据协议，不能直接套用当前仿真策略的归一化和动作单位。`serve_legacy_franka.py` 从已保存的原训练配置恢复模型，仅在策略输入/输出边界做以下转换：

- 使用 checkpoint 自带的 `caozilin/my_franka_dataset` 归一化，并校验其 SHA256。
- 原生预测10步、state未参与条件；输入仍按旧8维格式补齐第二个负指宽，不改变原模型。
- 输出前6维除以100还原米/弧度增量，夹爪负开正闭语义保持。换算已用真实录制中的目标位姿增量验证。

程序接口 `OpenPIServiceConfig.server_entrypoint` 可以显式指定这个策略启动文件，默认仍是 `scripts/serve_policy.py`。自定义策略入口会写入不可变实验身份，并在服务握手中再次校验；仍使用同一模型进程 guard、调度器、正式仿真后端和成功判定。没有新增任务专用物理循环。

这类结果标为**跨域测评**：当前 TaskTol 仿真seed不是该真机模型的训练样本，不能作为同训练集的checkpoint收敛对照。视频沿用统一 `http://127.0.0.1:8765/` 入口。
