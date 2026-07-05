# rl-stock-pro

一个用强化学习做 A 股单票训练、评估和次日买卖信号预测的 Python 项目。

这次重构解决了原项目的几个核心问题：

- 使用 `src/` + `pyproject.toml` 的现代项目结构
- 使用 `uv` 管理依赖
- 数据拉取支持指定股票、指定拉取区间
- 训练集和测试集日期可以独立配置
- 单只股票训练支持并行 5 轮训练，自动保留效果最好的模型
- 支持根据最新数据输出“下一交易日”的 `buy / hold / sell` 信号

## 目录结构

```text
.
├─ artifacts/
│  ├─ models/
│  └─ runs/
├─ data/
│  ├─ raw/
│  └─ splits/
│     ├─ train/
│     └─ test/
├─ src/
│  └─ rl_stock_pro/
│     ├─ cli.py
│     ├─ data.py
│     ├─ env.py
│     └─ training.py
├─ get_stock_data.py
├─ main.py
├─ pyproject.toml
└─ requirements.txt
```

## 环境安装

`uv` 已经作为主依赖管理方式，推荐直接使用：

```bash
uv sync
```

运行命令：

```bash
uv run rl-stock --help
```

也可以兼容旧入口：

```bash
uv run python main.py --help
uv run python get_stock_data.py --help
```

## 1. 拉取原始数据

只拉取一只股票：

```bash
uv run rl-stock fetch \
  --symbol sh.600036 \
  --start-date 2018-01-01 \
  --end-date 2025-05-27
```

拉取后直接按训练集 / 测试集日期切分：

```bash
uv run rl-stock fetch \
  --symbol sh.600036 \
  --start-date 2018-01-01 \
  --end-date 2025-05-27 \
  --train-start-date 2018-01-01 \
  --train-end-date 2024-12-31 \
  --test-start-date 2025-01-01 \
  --test-end-date 2025-05-27
```

如果你已经有 `data/raw/*.csv`，可以单独切分：

```bash
uv run rl-stock split \
  --symbol sh.600036 \
  --train-start-date 2018-01-01 \
  --train-end-date 2024-12-31 \
  --test-start-date 2025-01-01 \
  --test-end-date 2025-05-27
```

## 2. 训练模型

默认就是并行 5 轮训练，训练结束后会：

- 保存每一轮训练的模型、指标、轨迹
- 自动选出收益最好的模型
- 将最佳模型复制到 `artifacts/models/<symbol>/best_model.zip`

训练示例：

```bash
uv run rl-stock train \
  --symbol sh.601919 \
  --timesteps 30000 \
  --parallel-runs 5 \
  --window-size 10 \
  --device cpu
```

训练结果会生成：

- `artifacts/models/sh_600036/best_model.zip`
- `artifacts/models/sh_600036/best_metrics.json`
- `artifacts/models/sh_600036/best_trace.csv`
- `artifacts/models/sh_600036/training_summary.json`

## 3. 预测下一交易日买卖

训练完成后，可以直接用最近一条数据预测“下一交易日”的动作：

```bash
uv run rl-stock predict --symbol sh.600036
```

如果你当前已经持仓，可以把当前资金和持股数量传进去：

```bash
uv run rl-stock predict \
  --symbol sh.600036 \
  --current-cash 2500 \
  --current-shares 800
```

输出会包含：

- 最新一条行情日期
- 下一交易日建议动作：`sell` / `hold` / `buy`
- 三种动作的概率
- 当前读取的数据文件和模型文件

## 4. 参数说明

常用训练参数：

- `--timesteps`：每轮 PPO 训练步数
- `--parallel-runs`：并行训练轮数，默认 `5`
- `--window-size`：状态窗口长度
- `--initial-cash`：初始资金
- `--trading-fee`：交易手续费比例
- `--device`：`cpu` 或 `cuda`

常用数据参数：

- `--symbol`：股票代码，如 `sh.600036`
- `--start-date` / `--end-date`：原始数据拉取区间
- `--train-start-date` / `--train-end-date`：训练集日期
- `--test-start-date` / `--test-end-date`：测试集日期

## 说明

- 当前实现以“单只股票训练和次日动作预测”为核心。
- 强化学习结果高度依赖数据区间、特征、奖励函数和随机种子，输出信号不能直接视为真实投资建议。
- 如果需要继续扩展到批量股票训练、因子特征增强、Walk-Forward 验证或 GPU 训练调优，可以在当前结构上继续加。
