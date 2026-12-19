from alpha_factory.data_provider._data_cleaner import DataCleanerMixin
from alpha_factory.data_provider.unified_factor_builder import UnifiedFactorBuilder


def test_unified_factor_builder_inherits_cleaner_mixin() -> None:
    assert issubclass(UnifiedFactorBuilder, DataCleanerMixin)


def test_cleaner_methods_exposed() -> None:
    expected = [
        "_ensure_valid_assets",
        "_op_clean_daily",
        "_op_clean_adj",
        "_op_clean_basic",
        "_op_clean_limit",
        "_op_clean_suspend",
        "_op_clean_st",
        "_op_clean_disclosure",
        "_op_process_indicators",
    ]
    for method in expected:
        assert callable(getattr(DataCleanerMixin, method, None)), method
