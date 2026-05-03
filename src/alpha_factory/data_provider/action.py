from typing import Any, List, Callable, Dict, Optional, Union
import re
import importlib

import numpy as np
import polars as pl

from alpha_factory.utils.schema import F


def _softmax_weights(x: np.ndarray) -> np.ndarray:
    """将任意实数向量映射为正权重，且 sum=1（softmax）。"""
    e = np.exp(x - x.max())
    return e / e.sum()


class FactorsAction:
    """
    因子处理器基类，定义了因子处理器的基本接口和通用逻辑
    当前主要包含以下功能：
    1. 因子预处理。
    2. 因子合成。
    3. 标签因子生成。

    """

    def __init__(self, factors: List[str] | str):
        # 待处理的因子。或者待生成的因子名
        # 可以为字符串（正则表达式）或列表（明确列名）
        self.factors = factors

    def _cols_to_process(self, df: pl.DataFrame) -> List[str]:
        if self.factors is None:
            return df.columns
        elif isinstance(self.factors, str):
            pattern = re.compile(self.factors)
            return [c for c in df.columns if pattern.match(c)]
        else:
            return [c for c in self.factors if c in df.columns]

    """因子处理器接口，定义了 process 方法，接受一个 Polars DataFrame 作为输入，并返回一个新的 DataFrame 作为输出"""

    def process(self, df: pl.DataFrame) -> pl.DataFrame:
        raise NotImplementedError("Subclasses must implement the process method")


def _resolve_pre_process_function(action_name: str) -> Callable[[pl.Expr], pl.Expr]:
    """
    从字符串名称解析为可调用函数对象。
    优先从 pre_process_actions 模块查找，再从 polars_ta.wq 模块查找。

    Args:
        action_name: 函数名称（字符串）

    Returns:
        函数对象

    Raises:
        ValueError: 如果函数名无法解析
    """
    candidate_modules = [
        "alpha_factory.data_provider.actions.pre_process_actions",
        "polars_ta.wq",
    ]

    for module_name in candidate_modules:
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, action_name):
                return getattr(module, action_name)
        except (ImportError, AttributeError):
            continue

    # 如果都找不到，抛出有用的错误信息
    raise ValueError(
        f"无法解析预处理函数 '{action_name}'。"
        f"请确保该函数定义在 'pre_process_actions' 或 'polars_ta.wq' 模块中。"
    )


class NewFactors(FactorsAction):
    """新因子生成器，继承自 FactorsAction，重写 process 方法实现新因子生成"""

    def __init__(self, factors: List[str]):
        super().__init__(factors)


class LabelsFactors(NewFactors):
    """
    标签因子生成器，继承自 NewFactors，重写 process 方法实现标签因子生成
    生成的标签因子列名为函数名。一个函数生成一个标签因子，函数可以是任意接受 pl.LazyFrame 作为输入并返回 pl.LazyFrame 的函数。

    """

    def __init__(self, factors: List[Callable[[pl.LazyFrame], pl.LazyFrame]]):
        self.actions = factors
        self.names = [a.__name__ for a in factors]
        super().__init__(self.names)

    @property
    def selected_cols(self) -> List[str]:
        return self.names

    def process(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        for action in self.actions:
            lf = action(lf)
        return lf


class FactorsComposite(FactorsAction):
    """因子合成器，继承自 FactorsAction，重写 process 方法实现因子合成"""

    def __init__(self, factors: List[str] | str, name: str):
        super().__init__(factors)
        # 合成后的因子名
        self.name = name


class FactorsPreProcessor(FactorsAction):
    """
    因子预处理器，继承自 FactorsAction，重写 process 方法实现预处理逻辑
    actions 是一个函数列表，可以包含函数对象或字符串函数名。
    字符串会在初始化时自动转换为对应的函数对象（从 pre_process_actions 或 polars_ta.wq 模块查找）。
    预处理器会依次应用这些函数到指定的因子列上。
    比如，actions 可以包含去极值、标准化、回归残差等函数，这些函数会被依次应用到 factors 指定的列上，生成新的列覆盖原列

    示例：
        # 使用函数对象
        processor = FactorsPreProcessor(
            factors=['alpha1', 'alpha2'],
            actions=[my_function]
        )

        # 使用字符串函数名（自动查找）
        processor = FactorsPreProcessor(
            factors=['alpha1', 'alpha2'],
            actions=['my_cs_mad_zscore_resid', 'other_function']
        )

        # 混合使用
        processor = FactorsPreProcessor(
            factors=['alpha1', 'alpha2'],
            actions=['my_cs_mad_zscore_resid', my_function]
        )
    """

    def __init__(
        self,
        factors: List[str] | str,
        actions: List[Union[str, Callable[[pl.Expr], pl.Expr]]],
        use_pool_mask: bool = True,
    ):
        super().__init__(factors)
        # 预处理动作列表，每个动作都是一个函数或字符串
        # 字符串会被转换为对应的函数对象
        # 所有的预处理动作都是截面函数，在 DATE 维度上应用
        # https://github.com/wukan1986/polars_ta/blob/main/polars_ta/wq/preprocess.py
        self.actions: List[Callable[[pl.Expr], pl.Expr]] = []
        for action in actions:
            if isinstance(action, str):
                # 字符串函数名，需要解析
                self.actions.append(_resolve_pre_process_function(action))
            else:
                # 已经是函数对象
                self.actions.append(action)
        self.use_pool_mask = use_pool_mask

    def _apply_actions_to_cols(self, cols: List[str]) -> List[pl.Expr]:
        """构建嵌套应用所有actions后的表达式列表"""
        final_exprs = []
        for c in cols:
            expr = pl.col(c)
            for action in self.actions:
                expr = action(expr)
            final_exprs.append(expr.over(F.DATE).alias(c))
        return final_exprs

    def process(self, df: pl.DataFrame) -> pl.DataFrame:
        cols = self._cols_to_process(df)
        if not cols:
            return df

        has_mask = self.use_pool_mask and F.POOL_MASK in df.columns
        final_exprs = self._apply_actions_to_cols(cols)

        # 无mask 情况：直接应用预处理
        if not has_mask:
            return df.lazy().with_columns(final_exprs).collect()

        # 有mask 情况：Step 1 & 2
        # Step 1: 只保留池内股票，截面统计量只含池内数据（正确）
        # Step 2: 在池内截面上应用预处理，.over(DATE) 确保截面统计量仅含池内股票
        lf_pool = df.lazy().filter(pl.col(F.POOL_MASK)).with_columns(final_exprs)

        # Step 3: join 回原表
        # 使用 when-then-otherwise 确保非池内行保持原值，池内行使用新值
        keys = [F.DATE, F.ASSET]
        result = (
            df.lazy()
            .join(lf_pool.select(keys + cols), on=keys, how="left", suffix="_new")
            .with_columns(
                pl.when(pl.col(F.POOL_MASK))
                .then(pl.col(f"{c}_new"))
                .otherwise(pl.col(c))
                .alias(c)
                for c in cols
            )
            .drop([f"{c}_new" for c in cols])
        )
        return result.collect()


class FactorsRankComposite(FactorsComposite):
    """因子排名合成器，继承自 FactorsComposite，重写 process 方法实现因子排名合成。

    参数:
        factors:   待合成的因子列名（列表或正则字符串）。
        weights:   各因子权重字典。opt=True 时可省略（由 Optuna trial 自动采样）。
        name:      合成列名，默认 "RANK"。
        ascending: 排名方向，默认 False（值越大排名越靠前）。
        use_rank:  是否对各因子做截面 rank 后再加权，默认 True。
                   若因子已经过预处理（如 z-score），可设为 False 直接加权求和。
        opt:       是否使用 Optuna 自动采样权重，默认 False。
                   为 True 时必须同时传入 trial。
        trial:     Optuna Trial 对象。opt=True 时必须提供。
    """

    def __init__(
        self,
        factors: List[str] | str,
        weights: Optional[Dict[str, float]] = None,
        name: str = "RANK",
        ascending: bool = False,
        use_rank: bool = True,
        opt: bool = False,
        trial: Optional[Any] = None,
    ):
        super().__init__(factors, name)
        self.ascending = ascending
        self.use_rank = use_rank
        self.opt = opt
        self.trial = trial
        if opt:
            if trial is None:
                raise ValueError("opt=True 时必须提供 trial（Optuna Trial 对象）")
            self.weights: Dict[str, float] = {}
        else:
            if weights is None:
                raise ValueError("opt=False 时必须提供 weights 字典")
            self.weights = weights

    def process(self, df: pl.DataFrame) -> pl.DataFrame:
        cols = self._cols_to_process(df)
        if not cols:
            return df
        lf = df.lazy().sort(F.DATE)

        if self.opt:
            # Optuna 模式：通过 trial.suggest_float 采样原始权重，再经 softmax 归一化
            raw = np.array(
                [self.trial.suggest_float(f"w_{col}", 0.0, 1.0) for col in cols]
            )
            resolved_weights = _softmax_weights(raw).tolist()
        else:
            # 普通模式：使用预设权重字典并归一化
            resolved_weights = [float(self.weights.get(col, 0.0)) for col in cols]
            total_weight = sum(resolved_weights)
            if total_weight == 0:
                resolved_weights = [1.0 / len(cols)] * len(cols)  # 等权重
            else:
                resolved_weights = [
                    w / total_weight for w in resolved_weights
                ]  # 权重归一化

        if self.use_rank:
            # 截面排名后加权：消除因子量纲差异（适合未预处理的原始因子）
            terms = [
                pl.col(col).rank(descending=self.ascending).over(F.DATE) * w
                for col, w in zip(cols, resolved_weights)
            ]
        else:
            # 直接加权求和：适合已经过预处理（如 z-score）的因子
            terms = [
                pl.col(col).cast(pl.Float64) * w
                for col, w in zip(cols, resolved_weights)
            ]
        composite_expr = pl.sum_horizontal(terms)

        return lf.with_columns(composite_expr.alias(self.name)).collect()
