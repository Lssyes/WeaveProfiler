# WeaveProfiler

[English](README_EN.md)

看清一个 GPU kernel **内部**的时间是怎么花的：每个 warp 在什么时候做什么、等了多久、异步访存同时在途几个，以及同一时刻硬件的利用率。给它 kernel 的源码和一条能跑起来的命令，它给出一张经过校验的时间线图、一份数字摘要和一个可以在 Perfetto 里细看的文件。

它是给编程 agent 用的工具：你把优化 kernel 的任务交给 agent，agent 调用它，把图和结论交给你。

> **当前状态：重写进行中。** 这个分支只有骨架：目录结构、各模块的接口、四种文件格式的定义和校验。`weaveprof` 的各条命令还不能用，执行时会明确报"尚未实现"。

## 支持范围（第一版）

| | |
|---|---|
| 设备 | NVIDIA H20 |
| kernel 的写法 | CUDA C++ |
| 规模 | 单机，可以多卡（每张卡一个进程） |
| agent | Claude Code、Qwen Code、Antigravity |

## 安装

需要 [uv](https://docs.astral.sh/uv/)。

```
uv tool install <本仓库地址>
<上一条命令打印的绝对路径>/weaveprof install --agent claude-code|qwen|antigravity
```

第一条把引擎装进它自己的环境，不动别的 Python 环境。第二条把说明书、工具和保护规则登记到你的 agent 里。

## 使用

装好之后，让你的 agent 用它。比如对 agent 说："用 WeaveProfiler 看一下这个 kernel 的时间花在哪。"

agent 会自己读源码、写好输入文件、调用工具、检查结果，然后把图交给你。需要你来定的事（比如采集硬件数据时同不同意对采集工具用 sudo），它会停下来问你。

## 开发与排查

```
uv sync            # 建环境，装依赖
uv run pytest      # 跑测试（不需要 GPU）
uv run ruff check  # 静态检查
```

`weaveprof` 命令是引擎的内部入口，agent 平时不直接用它：

| 命令 | 做什么 |
|---|---|
| `weaveprof profile <源码目录> <输入目录> --hardware off\|direct\|sudo [--out <目录>]` | 剖析一次；标准输出的最后一行是 JSON 结果 |
| `weaveprof doctor` | 报告这台机器的环境事实 |
| `weaveprof verify <产物目录>` | 验证封签 |
| `weaveprof trace <产物目录> --sm 3,17` | 从留下的完整记录重新导出 Perfetto 文件 |
| `weaveprof clean` | 清理默认运行目录 |
| `weaveprof mcp`、`weaveprof install` | 由 agent 宿主和安装过程调用 |

代码怎么分层见 `src/weaveprof/__init__.py` 开头的说明；每个模块的开头写了它负责什么、不负责什么。

设计文档在 `docs/` 下：`spec.md` 是设计规格，`ui.md` 是接口定义（三个输入文件、`profile` 的调用、产物目录、反馈）。代码里的 "Spec N"、"UI N" 指的就是这两份文件的第 N 节。

## 许可证

[Apache License 2.0](LICENSE)。
