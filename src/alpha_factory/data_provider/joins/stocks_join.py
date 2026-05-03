import polars as pl

from alpha_factory.data_provider.benchmark import FactorsJoin
from alpha_factory.data_provider.stock_assets_manager import StockAssetsManager
from alpha_factory.utils.schema import F


class StocksJoin(FactorsJoin):
    """
    StockAssetsManager 中包含了股票的基础信息，例如上市日期、行业分类、市值等，这些信息对于因子计算非常重要。
    通过 StocksJoin，可以将这些基础信息 join 到因子表中，作为虚拟列参与因子表达式计算。例如，可以 join 上市日期等信息，供后续因子计算使用。

    StockAssetsManager并不是标准的Factors 因子库，并且不需要按照日期进行 join
    """

    def join(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        """
        将股票的基础信息 join 到因子表中，作为虚拟列参与因子表达式计算
        例如，可以 join 上市日期等信息，供后续因子计算使用。
        """
        assets = StockAssetsManager().get_properties()

        assets = assets.lazy().select(
            [
                F.ASSET,
                pl.col("list_date").alias("LIST_DATE"),
                pl.col("exchange").alias("EXCHANGE"),
                pl.col("market").alias("MARKET_TYPE"),
            ]
        )

        lf = lf.join(assets, on=F.ASSET, how="left")

        return lf
