# rl-stock-pro

一个面向 A 股日线数据的强化学习策略研究与信号筛选工具。

这次改造后的重点不是“训练一只股票然后输出一句买卖建议”，而是把项目收敛成一个更可信、更可复现、更接近真实使用流程的研究工具：

- 使用 `train / validation / test` 三段式切分，避免直接用测试集选模型
- 默认保留验证集选模结果和测试集最终验收结果
- 支持 `walk-forward` 滚动验证
- 支持批量 `screen` 导出每日候选信号表
- 输出统一实验报告，便于比较策略是否真的优于基准

## 项目定位

推荐把这个项目理解为：

`A 股强化学习策略研究与信号筛选工具`

更适合的使用场景：

- 研究单票或股票池上的 RL 交易策略
- 快速比较训练结果、回测结果、基准超额收益
- 每天导出一个候选信号列表，缩小人工复盘范围

不建议把它包装成“自动交易系统”或“直接给出投资结论”的产品。

## 目录结构

```text
.
├── artifacts/
│   ├── backtests/
│   ├── models/
│   ├── runs/
│   ├── signals/
│   └── walk_forward/
├── data/
│   ├── raw/
│   └── splits/
│       ├── train/
│       ├── validation/
│       └── test/
├── src/
│   └── rl_stock_pro/
│       ├── cli.py
│       ├── data.py
│       ├── env.py
│       └── training.py
├── tests/
├── main.py
├── get_stock_data.py
└── pyproject.toml
```

## 安装

推荐使用 `uv`：

```bash
uv sync
```

查看命令：

```bash
uv run rl-stock --help
```

兼容旧入口：

```bash
uv run python main.py --help
uv run python get_stock_data.py --help
```

## 典型工作流

### 1. 拉取原始数据

```bash
uv run rl-stock fetch \
  --symbol sh.601919 \
  --start-date 2007-06-26 \
  --end-date 2025-05-27
```

### 2. 切分 train / validation / test

```bash
uv run rl-stock split \
  --symbol sh.601919 \
  --train-start-date 2007-06-26 \
  --train-end-date 2020-12-31 \
  --validation-start-date 2021-01-04 \
  --validation-end-date 2022-12-30 \
  --test-start-date 2023-01-03 \
  --test-end-date 2025-05-27
```

也可以在 `fetch` 时直接同时切分：

```bash
uv run rl-stock fetch \
  --symbol sh.601919 \
  --start-date 2007-06-26 \
  --end-date 2025-05-27 \
  --train-start-date 2007-06-26 \
  --train-end-date 2020-12-31 \
  --validation-start-date 2021-01-04 \
  --validation-end-date 2022-12-30 \
  --test-start-date 2023-01-03 \
  --test-end-date 2025-05-27
```

### 3. 训练模型

现在的训练逻辑是：

- 在 `train` 集上训练
- 用 `validation` 集做多次并行训练结果的选模
- 只在 `test` 集上做最终验收
- 交易执行默认加入仓位步长、最小 100 股、滑点、卖出印花税和近似涨跌停拦截

```bash
uv run rl-stock train \
  --symbol sh.601919 \
  --timesteps 30000 \
  --parallel-runs 5 \
  --window-size 10 \
  --device cpu
```

主要产物：

- `artifacts/models/<symbol>/best_model.zip`
- `artifacts/models/<symbol>/best_validation_metrics.json`
- `artifacts/models/<symbol>/best_test_metrics.json`
- `artifacts/models/<symbol>/training_summary.json`

### 3.1 批量训练股票池

```bash
uv run rl-stock train-batch
```

或指定股票：

```bash
uv run rl-stock train-batch \
  --symbol sh.601919 \
  --symbol sh.600036 \
  --continue-on-error
```

默认汇总输出：

- `artifacts/batches/latest_train_batch.json`

批量结果会按测试集超额收益、Sharpe 和总收益排序，方便快速看哪几个标的值得继续复盘。

### 4. 回测最佳模型

```bash
uv run rl-stock backtest --symbol sh.601919
```

默认会读取测试集；结果会保存到：

- `artifacts/backtests/<symbol>/latest_backtest.json`

### 5. 生成单票信号

```bash
uv run rl-stock predict --symbol sh.601919
```

默认使用 `raw` 数据的最新一行，输出内容包括：

- 下一交易日建议动作
- `buy / hold / sell` 概率
- 置信度
- 执行假设说明

### 6. 批量筛选股票池

对所有已训练模型做信号排名：

```bash
uv run rl-stock screen
```

或指定股票：

```bash
uv run rl-stock screen \
  --symbol sh.601919 \
  --symbol sh.600036
```

默认导出：

- `artifacts/signals/latest_signals.csv`

排序规则：

- 先排 `buy`
- 再按 `buy` 概率
- 再按测试集超额收益
- 再按测试集 Sharpe

### 6.1 生成静态仪表盘

```bash
uv run rl-stock dashboard
```

默认输出：

- `artifacts/dashboard/index.html`

仪表盘会聚合：

- 最新信号
- 训练集选模结果
- 测试集最终结果
- walk-forward 摘要

### 6.2 本地打开仪表盘

```bash
uv run rl-stock serve-dashboard --port 8000
```

然后访问：

- `http://127.0.0.1:8000/`

### 7. 做 walk-forward 验证

```bash
uv run rl-stock walk-forward \
  --symbol sh.601919 \
  --train-size 1200 \
  --test-size 240 \
  --step-size 120 \
  --timesteps 30000
```

每个 fold 会自动从训练窗口里再切一段验证集用于选模。

### 8. 生成统一实验报告

JSON：

```bash
uv run rl-stock report --symbol sh.601919
```

Markdown：

```bash
uv run rl-stock report --symbol sh.601919 --format markdown
```

## 关键设计说明

### 为什么要加 validation

旧流程直接用测试集挑最佳 run，会让测试集失去“最终验收”的意义。  
现在测试集只用于最后报告结果，验证集才参与选模。

### 为什么保留基准比较

单看收益没有意义。回测和训练指标里会同时输出：

- 总收益
- 年化收益
- 年化波动
- Sharpe
- 最大回撤
- 胜率
- 相对 `buy-and-hold` 的超额收益

如果 RL 不能稳定优于基准，就没有真实使用价值。

### 为什么要做 screen

真实用户不会每天只盯一只股票。  
`screen` 让这个项目从“单票实验脚手架”往“可用研究工具”迈了一步。

## 测试

运行最基本的回归测试：

```bash
python -m unittest discover -s tests
```

当前测试覆盖：

- 数据切分是否正确生成 train / validation / test
- 是否阻止时间区间重叠
- 交易环境是否遵守最小交易单位和涨跌停约束
- 实验报告是否读取验证集和测试集结果
- 批量筛选是否能导出排名 CSV
- 仪表盘是否能生成 HTML 文件
- 批量训练汇总是否能正确排序并处理失败任务

## 当前仍然存在的边界

这次改造解决了可信度和可用性的第一层问题，但项目仍然不是实盘系统。还没有覆盖：

- 滑点、涨跌停、最小成交单位、印花税等更真实的交易约束
- 多因子特征工程和更复杂的 baseline
- Web UI / API 服务层
- 自动化定时任务与生产部署

如果你要继续把它做成一个真正可交付的产品，下一步最值得做的是：

1. 更真实的交易约束建模
2. 多股票池批量训练和统一实验面板
3. 简单的 Web 页面或 API 服务
