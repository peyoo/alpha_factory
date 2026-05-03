from abc import ABC

import polars as pl


class FactorsJoin(ABC):
    """
    对基础的因子库进行 join 操作的抽象类，提供统一的接口和结构，方便后续实现具体的 join 逻辑。
    """

    def join(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        pass

    def finaloutput(self):
        pass
