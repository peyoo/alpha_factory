from datetime import date, timedelta
from typing import List

import polars as pl

from alpha_factory.utils.schema import F


class MainJoin:
    def __init__(
        self, start_date, end_date, names: List[str] = None, midles: List[str] = None
    ):
        self.start_date = start_date
        self.end_date = end_date
        # 最终输出的列
        self.names = names
        # 表示表达式或者后面action所需要的中间列，
        self.midles = midles

    def select_cols(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        if self.names is not None:
            available_cols = lf.columns
            selected_cols = [col for col in self.names if col in available_cols]
            missing_cols = set(self.names) - set(selected_cols)
            if missing_cols:
                print(f"⚠️ 警告: 以下列在数据中未找到，将被忽略: {missing_cols}")
            return lf.select([F.DATE, F.ASSET] + selected_cols)
        else:
            return lf

    def join(self, lf=None):
        main_lf = self._scan_with_lookback(self.start_date, self.end_date, lookback=30)
        if lf is not None:
            lf = main_lf.join(lf, on=[F.DATE, F.ASSET], how="left")
        else:
            lf = main_lf
        return lf

    def _scan_with_lookback(
        self, start_date: date, end_date: date, lookback: int
    ) -> pl.LazyFrame:
        """按年份扫描因子库，并基于 lookback 预热历史窗口。

        参数:
            start_date: 起始日期（date 对象）。
            end_date: 结束日期（date 对象）。
            lookback: 预热窗口（交易日近似转换为自然日）。
        """
        # 预估预热所需的起始日期（交易日天数 * 1.5 倍近似自然日）
        effective_start = start_date - timedelta(days=int(lookback * 1.5) + 7)

        scans = []
        for year in range(effective_start.year, end_date.year + 1):
            file_path = self.factor_dir / f"{year}.parquet"
            if file_path.exists():
                # ✅ ASSET 保存为 String，concat 后统一转为 Categorical
                scans.append(pl.scan_parquet(file_path))

        if not scans:
            raise FileNotFoundError(
                f"数据区间 {start_date.strftime('%Y%m%d')}-{end_date.strftime('%Y%m%d')} 无可用文件"
            )

        # concat 后统一 cast 为当前 session 的 Categorical，与 _static_props join 保持一致
        return (
            pl.concat(scans)
            .filter(pl.col(F.ASSET).is_not_null())
            .filter(pl.col("DATE") <= end_date)
            .filter(pl.col("DATE") >= effective_start)
        )
