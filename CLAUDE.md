# CLAUDE.md — Alpha-Factory 仓库指南

本文件为 Claude Code 提供仓库级指导，与 `.github/copilot-instructions.md` 保持同步。内容简洁、可执行。

## 目录与关键模块
- 源代码: `src/alpha_factory/`（src-layout）
  - CLI: `cli/`（入口 `cli/main.py`，Typer 命令 `quant`）
  - 配置: `config/`（`strategy.py`、`base.py` 的 `settings`）
  - 数据层: `data_provider/`（`data_provider.py`、`unified_factor_builder.py`、`_data_cleaner.py`、`benchmark.py` + `benchmarks/`、`actions/`）
  - 评估/回测: `evaluation/`（`single/`、`batch/`、`backtest/`、`analysis/`）
  - 挖掘/ML: `gp/`（DEAP 遗传编程）、`ml/`（LightGBM、降维）
  - 算子/补丁/工具: `polars/`、`patch/`、`utils/`（列名常量 `F` 在 `utils/schema.py`）
- 表达式库: `expression/`；开发脚本: `scripts/`、`examples/`；测试: `tests/test_*.py`
- 数据与产物（已 gitignore）: `data/raw/`、`data/warehouse/`、`output/`、`html_reports/`

## 必会命令
- 同步依赖: `uv sync`
- 运行 CLI: `uv run quant --help`（子命令：`sync / eval / evals / bt / pure / gp / group / ml / opt / trades / clean / status`）
- 静态检查: `uv run ruff check src tests scripts`
- 格式化: `uv run ruff format <files>`
- 运行测试: `uv run pytest -q`（提交时 pre-commit 会自动跑全量 pytest + ruff + ruff-format）

## 代码风格与约定
- Python 3.11，强制类型注解，函数小而清晰；`line-length = 88`（ruff）。
- 数据操作优先 `polars` 的 Lazy API，表达式优先，避免循环遍历行与 `map_elements`；仅第三方强制时用 pandas。
- 列名统一使用 `alpha_factory.utils.schema.F` 常量（如 `F.DATE`、`F.ASSET`、`F.POOL_MASK`），不要硬编码列名字符串。
- 路径统一用 `pathlib.Path` + `alpha_factory.config.base.settings`，禁止硬编码路径。
- 日志优先 `loguru`；核心层避免直接 `print`，终端展示放 `cli/`。
- 参考实现: `src/alpha_factory/data_provider/data_provider.py`。
- 注：`docs/code-style.md` 部分内容已过时（如 Python 3.12、`_DATE_`/`_ASSET_`、`alpha.utils`），以本文件与当前代码为准。

## 架构要点
- 数据流：`TushareDataService` → `data/raw/*.h5` → `UnifiedFactorBuilder` → `data/warehouse/unified_factors/{year}.parquet` → `DataProvider.load_pool_data` → 评估/回测/GP。
- 基准：`Benchmark` 基类（`benchmark.py`）+ `benchmarks/{hs300,micro_cap}.py`，产物在 `data/warehouse/benchmarks/`。
- 回测双引擎 `backtest_daily_evolving` 与 `backtest_quick_daily` 需保持结果一致（有回归测试，改动能算逻辑时必跑）。
- `gp/generator.py` 依赖 `patch/deap_patch.py` 的 monkey-patch；分子表达式最终由 `expr_codegen` 编译。

## 测试与变更惯例
- 非 trivial 更改必须配套 `tests/` 下的测试，用合成小样本数据覆盖边界（停牌、涨跌停、空值、日期边界等）。
- 关键逻辑可加 `assert` 自检（日期连续性、非空、索引一致性）。
- 改核心模块前先运行并报告 `uv run pytest -q`；提交前确认 `uv run ruff check src tests scripts` 与全量测试通过。
- 复用现有函数与约定，不重复实现；不确定时先提问，避免臆测。

## Git 提交规范
- 使用中文，Conventional Commits：`<type>: <描述>`（如 `feat: ...`、`fix: ...`、`refactor: ...`、`docs: ...`、`test: ...`、`chore: ...`）。
- 仅在用户明确要求时提交；提交信息聚焦“为什么”。

## 安全与敏感数据
- 不提交凭证、API Key（`TUSHARE_TOKEN` 在本地 `.env` 或环境变量，已 gitignore）。
- `data/`、`output/`、`.claude/` 不纳入版本控制；大文件勿入库。
