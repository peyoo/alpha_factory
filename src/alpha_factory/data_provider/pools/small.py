from typing import List

import polars as pl

from alpha_factory.data_provider.pool import PoolUniverse
from alpha_factory.utils.schema import F


class SmallPool(PoolUniverse):
    def pool(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        return lf.filter(F.ASSET.is_in(["000001.SZ", "000002.SZ", "000004.SZ"]))

    def buy_able(self, lf: pl.LazyFrame, exprs: List) -> pl.LazyFrame:
        return lf.filter(F.ASSET.is_in(["000001.SZ", "000002.SZ"]))
