from abc import ABC

import polars as pl


class Universe(ABC):
    def load(self) -> pl.LazyFrame:
        """加载全量数据，返回 LazyFrame"""
        return None

    def sync(self, start, end):
        """同步数据，增量更新"""
        pass
