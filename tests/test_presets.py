"""Unit tests for bond presets and bucket inference."""

from src.presets import (
    BOND_PRESETS,
    BUCKETS,
    DEFAULT_IMPORT_PRESETS,
    get_bond_preset,
    get_bucket_meta,
    infer_bucket,
)


def test_default_import_presets_all_pure_and_registered():
    assert len(DEFAULT_IMPORT_PRESETS) == 9
    for code in DEFAULT_IMPORT_PRESETS:
        preset = get_bond_preset(code)
        assert preset is not None
        assert preset.is_pure_bond is True
        assert preset.bucket in BUCKETS


def test_secondary_bond_control_marked_non_pure():
    preset = get_bond_preset("110008")
    assert preset is not None
    assert preset.is_pure_bond is False


def test_bucket_meta_tenors():
    assert get_bucket_meta("short_credit").bench_tenor == "tsy_y1"
    assert get_bucket_meta("rate_1_3y").bench_tenor == "tsy_y3"
    assert get_bucket_meta("mid_long_credit").bench_tenor == "tsy_y5"
    assert get_bucket_meta("rate_long").bench_tenor == "tsy_y10"
    assert get_bucket_meta("unknown_bucket").bench_tenor == "tsy_y5"


def test_infer_bucket_keywords():
    assert infer_bucket("XX中短债A", "债券型-中短债", "") == "short_credit"
    assert infer_bucket("XX中债1-3年国开债A", "指数型-固收", "") == "rate_1_3y"
    assert infer_bucket("XX中债7-10年国开债A", "指数型-固收", "") == "rate_long"
    assert infer_bucket("XX30年期国债指数A", "指数型-固收", "") == "rate_long"
    assert infer_bucket("XX纯债债券A", "债券型-长债", "中债综合指数") == "mid_long_credit"
    assert infer_bucket(None, None, None) == "mid_long_credit"
    assert "003376" in BOND_PRESETS


def test_policy_bank_and_broad_bond_index_buckets():
    assert infer_bucket("景顺长城中债0-3年政策性金融债指数A", "指数型-固收") == "rate_1_3y"
    assert infer_bucket("华夏亚债中国指数A", "指数型-固收", "iBoxx亚债基金中国指数") == "mid_long_rate"
    assert infer_bucket("华夏亚债中国指数A") == "mid_long_rate"
    assert infer_bucket(None, "指数型-固收", "iBoxx亚债中国指数") == "mid_long_rate"
    assert get_bucket_meta("mid_long_rate").bench_tenor == "tsy_y5"
