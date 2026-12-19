import ast
import hashlib
import inspect
from abc import abstractmethod, ABC
from dataclasses import dataclass, field
from datetime import date, timedelta, datetime
from pathlib import Path
from typing import Optional, List

import polars as pl
import yaml
from loguru import logger

from alpha_factory.config.base import settings
from alpha_factory.data_provider.trade_calendar_manager import TradeCalendarManager

# 所有 Benchmark 的统一默认起始日期
DEFAULT_BENCHMARK_START_DATE = date(2017, 1, 1)


@dataclass
class Feature:
    FID: str  # 因子ID，唯一标识一个因子，例如 "momentum_5d"、"volatility_20d" 等
    dtype: (
        pl.DataType
    )  # 数据类型，使用 Polars 的 DataType 定义，例如 pl.Float32、pl.Date 等
    lookback_period: int = 0  # 回溯期，单位为交易日，表示计算该因子需要回溯多少个交易日的数据，例如 0 表示仅使用当天数据，5 表示需要回溯5个交易日的数据
    formula: Optional[str] = (
        None  # 计算公式，供评估层择时计算使用，格式为字符串表达式，例如 "col1 + col2 * 0.5"
    )
    description: Optional[str] = None  # 因子描述信息
    dependencies: List[str] = field(default_factory=list)  # 依赖的其他 FID 列表


class FactorsLibrary(ABC):
    """
    因子库基类
    """

    _library_registry: dict[str, type["FactorsLibrary"]] = {}

    name: str = None  # 因子库名称

    factors_file_dir: Path = None  # 因子数据文件存储目录，子类可覆盖以指定不同目录

    schema: list[Feature] = None  # 子类可定义自己的数据结构

    def __init_subclass__(cls, **kwargs):
        """子类定义时自动注册到 _library_registry"""
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "__abstractmethods__", None):
            FactorsLibrary._library_registry[cls.__name__] = cls
            logger.debug(f"✓ 注册 FactorsLibrary: {cls.__name__}")

    @classmethod
    def list_all_libraries(cls) -> dict[str, type["FactorsLibrary"]]:
        """返回所有已注册的 因子库Factors 子类字典

        Returns:
            dict: {class_name: class_type}，例如 {"HS300Benchmark": HS300Benchmark, ...}
        """
        return cls._library_registry.copy()

    def __init__(self):
        self.meta = (
            self._factors_library_meta()
        )  # 用于存储因子库的元信息、更新日志等辅助信息，子类可在 sync() 中更新此字段

    def sync(self, force_rebuild: bool = False):
        """
        因子库数据更新
        同步数据的统一接口，子类可Override以实现具体的同步逻辑
        """
        logger.info(f"🔄 同步 {self.__class__.__name__} 数据")

        rebuild = False
        last_update = self.meta.get("last_update", None)
        cur_source_hash = self._source_hash()
        if (
            force_rebuild  # 手动强制重建
            or last_update is None  # 首次更新
            or cur_source_hash != self.meta.get("source_hash", None)
        ):  # 数据构建逻辑变化
            rebuild = True
        calendar_mgr = TradeCalendarManager()

        end = calendar_mgr.trading_date(date.today())  # 确保交易日历是最新的

        if rebuild:
            logger.info(
                f"⚡ 因数据源变化或强制重建，正在重新构建 {self.__class__.__name__} 数据"
            )
            start = DEFAULT_BENCHMARK_START_DATE

        else:
            # 将last_update 转换为 date 对象（如果是字符串）
            last_update_day = datetime.strptime(last_update, "%Y%m%d").date()
            if last_update_day >= end:
                logger.info(f"✅ {self.__class__.__name__} 数据已是最新，无需更新")
                return

            logger.info(
                f"📅 {self.__class__.__name__} 数据上次更新于 {last_update_day}，正在增量更新至 {end}"
            )

            start = calendar_mgr.offset(
                last_update_day, 1
            )  # 从上次更新的下一个交易日开始更新

        self.update(start, end)
        # 更新元信息
        # 格式化输出 年月日格式的字符串，确保 YAML 文件可读性
        self.meta["last_update"] = end.strftime("%Y%m%d")
        self.meta["source_hash"] = cur_source_hash
        # 将更新后的 meta 写回文件
        meta_path = self._factors_library_meta_path()
        with meta_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.meta, f)

    @abstractmethod
    def update(self, start: date, end: date, rebuild: bool = False):
        """向后兼容的更新方法"""

        pass

    @abstractmethod
    def load(
        self, start: date = None, end: date = None, cols: list[str] = None
    ) -> pl.LazyFrame:
        """加载因子数据的统一接口，子类可Override以实现具体的加载逻辑"""
        logger.info(f"📂 加载 {self.__class__.__name__} 数据")
        # 默认实现：无操作，子类可Override
        return pl.LazyFrame()

    def _factors_library_meta(self):
        """构造因子库元数据文件的完整路径

        元数据文件用于存储因子库的统计信息、更新日志等辅助信息，便于管理和监控。

        Returns:
            pl.Path 对象，指向因子库元数据文件的完整路径
        """
        path = self._factors_library_meta_path()
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            return data

    def _source_hash(self) -> str:
        """计算数据源的哈希值，用于判断数据是否发生变化，决定是否需要更新

        默认实现返回空字符串，表示不区分数据源变化。子类可Override以实现具体的哈希计算逻辑。
        """
        # 1. 获取源码
        source = inspect.getsource(self.__class__)
        # 2. 解析为 AST 树（此时注释已被忽略）
        tree = ast.parse(source)
        # 3. 将 AST 树转回不含注释的标准格式字符串（dump 或 unparse）
        # ast.unparse 在 Python 3.9+ 中可用，能生成去注释后的标准代码
        clean_code = ast.unparse(tree)

        return hashlib.md5(clean_code.encode()).hexdigest()

    def _factors_library_meta_path(self):
        return self.factors_file_dir / f"{self.name}_meta.yaml"


class FactorsJoin(ABC):
    """因子库Join基类

    定义了因子库之间的join接口，支持在因子表达式中将多个因子库的数据按日期进行join。

    并挑选待输出的因子列
    """

    # def __init__(self,factors:FactorsLibrary):
    #     self.factors = factors

    @abstractmethod
    def join(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        """将当前因子库的数据 join 到输入的 LazyFrame 中

        Args:
            lf: 输入的 LazyFrame，至少包含 DATE 列

        Returns:
            join 后的 LazyFrame，包含原有列 + 当前因子库的列
        """
        return lf

    def final_cols(self) -> List[str]:
        """返回最终输出的因子列列表，供评估层择时计算使用

        默认实现返回 join 后的所有列，子类可Override以指定特定的列
        """
        return []  # 默认返回 None，表示使用 join 后的所有列

    def all_cols(self) -> List[str]:
        """返回中间计算的因子列列表，供评估层择时计算使用

        默认实现返回 None，表示不区分中间列和最终列
        一般不用区分中间列和最终列，除非某些列仅用于计算但不直接参与择时评估。
        """
        return []  # 默认返回 None，表示不区分中间列和最终列


class Benchmark(FactorsLibrary):
    """基准时间序列管理器

    存储结构：Parquet (DATE: Date, ret: Float32)
    支持增量更新、lazy加载、因子表达式中的join以及评估层的择时计算。
    """

    _benchmark_registry: dict[str, type["Benchmark"]] = {}

    def __init_subclass__(cls, **kwargs):
        """子类定义时自动注册到 Benchmark 专用注册表"""
        super().__init_subclass__(**kwargs)
        if cls.__name__ != "Benchmark":
            Benchmark._benchmark_registry[cls.__name__] = cls
            logger.debug(f"✓ 注册 Benchmark: {cls.__name__}")

    @classmethod
    def list_all_benchmarks(cls) -> dict[str, type["Benchmark"]]:
        """返回所有已注册的 Benchmark 子类字典"""
        return cls._benchmark_registry.copy()

    def __init__(
        self, name: str, default_start_date: date = DEFAULT_BENCHMARK_START_DATE
    ):
        self.name = name
        self._cache_path = settings.BENCHMARKS_DIR / f"{self.name}.parquet"
        self._default_start_date = default_start_date
        self._data = None

    def _get_last_date(self) -> Optional[date]:
        """读取本地已有数据的最大日期，文件不存在则返回 None"""
        if not self._cache_path.exists():
            return None
        try:
            result = (
                pl.scan_parquet(self._cache_path)
                .select(pl.col("DATE").max())
                .collect()
                .item(0, 0)
            )
            return result
        except Exception as e:
            logger.debug(f"读取 {self.name} 最大日期失败: {e}")
            return None

    def update(self, end_date: Optional[date] = None) -> None:
        """增量同步：只拉取 max_date 之后的数据

        Args:
            end_date: 结束日期，默认为今天
        """
        last_date = self._get_last_date()
        start_date = (
            (last_date + timedelta(days=1)) if last_date else self._default_start_date
        )
        end_date = end_date or date.today()

        if start_date > end_date:
            logger.info(f"💡 {self.name} 已是最新数据 (至 {last_date})，无需更新")
            return

        logger.info(f"📡 正在更新 {self.name}，日期范围 {start_date} ~ {end_date}")
        new_df = self._fetch(start_date, end_date)

        if new_df.is_empty():
            logger.warning(f"⚠️ 获取 {self.name} 数据为空")
            return

        # 增量合并：保留已有数据 + 追加新数据，去重
        if self._cache_path.exists():
            existing = pl.read_parquet(self._cache_path)
            combined = pl.concat([existing, new_df]).unique("DATE").sort("DATE")
        else:
            combined = new_df.sort("DATE")

        # 确保目录存在
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        combined.write_parquet(self._cache_path)

        max_date = combined.select(pl.col("DATE").max()).item(0, 0)
        logger.info(f"✅ {self.name} 更新完成，数据至 {max_date}")

    def load_returns(self, start_date: date, end_date: date) -> pl.LazyFrame:
        """加载指定日期范围的基准收益率序列 (LazyFrame)

        返回结构: (DATE, ret)
        用途：
        1. 因子计算时作为虚拟资产join
        2. 评估层择时和基准对比

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            pl.LazyFrame with columns [DATE, ret]
        """
        if not self._cache_path.exists():
            logger.warning(f"⚠️ {self.name} 数据文件不存在，请先调用 update()")
            return pl.LazyFrame(schema={"DATE": pl.Date, "ret": pl.Float32})

        return (
            pl.scan_parquet(self._cache_path)
            .filter((pl.col("DATE") >= start_date) & (pl.col("DATE") <= end_date))
            .select([pl.col("DATE"), pl.col("ret")])
        )

    def load_statistics(self, start_date: date, end_date: date) -> pl.LazyFrame:
        """加载指定日期范围的完整统计指标 (LazyFrame)

        基类默认只返回 (DATE, ret)。子类可Override以返回更多统计列。

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            pl.LazyFrame with all available columns
        """
        if not self._cache_path.exists():
            logger.warning(f"⚠️ {self.name} 数据文件不存在，请先调用 update()")
            return pl.LazyFrame(schema={"DATE": pl.Date, "ret": pl.Float32})

        return pl.scan_parquet(self._cache_path).filter(
            (pl.col("DATE") >= start_date) & (pl.col("DATE") <= end_date)
        )

    @abstractmethod
    def _fetch(self, start_date: date, end_date: date) -> pl.DataFrame:
        """子类实现：从数据源拉取 [start_date, end_date] 范围的数据

        Returns:
            pl.DataFrame with columns [DATE: Date, ret: Float32]
            ret 为日收益率（百分比形式，例 0.01 代表 1%）
        """
        pass

    def load(self):
        """向后兼容的懒加载方法"""
        if self._cache_path.exists():
            self._data = pl.scan_parquet(self._cache_path)
        return self
