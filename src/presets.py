"""Verified bond fund bucket definitions and preset registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class BucketMeta:
    """Metadata mapping a bond style bucket to its ChinaBond Treasury anchor."""

    bucket: str
    label: str
    bench_tenor: str
    tenor_label: str
    short_label: str


@dataclass(frozen=True)
class BondPreset:
    """Verified preset metadata for an off-exchange bond fund."""

    code: str
    name: str
    bucket: str
    is_pure_bond: bool = True
    notes: str = ""


BUCKETS: dict[str, BucketMeta] = {
    "short_credit": BucketMeta(
        bucket="short_credit",
        label="短债 / 中短信用",
        bench_tenor="tsy_y1",
        tenor_label="1Y国债",
        short_label="短债",
    ),
    "rate_1_3y": BucketMeta(
        bucket="rate_1_3y",
        label="1-3年政金/利率",
        bench_tenor="tsy_y3",
        tenor_label="3Y国债",
        short_label="1-3Y利率",
    ),
    "mid_long_credit": BucketMeta(
        bucket="mid_long_credit",
        label="中长纯债 / 信用",
        bench_tenor="tsy_y5",
        tenor_label="5Y国债",
        short_label="中长债",
    ),
    "mid_long_rate": BucketMeta(
        bucket="mid_long_rate",
        label="中长利率债",
        bench_tenor="tsy_y5",
        tenor_label="5Y国债",
        short_label="中长利率",
    ),
    "rate_long": BucketMeta(
        bucket="rate_long",
        label="长久期利率债",
        bench_tenor="tsy_y10",
        tenor_label="10Y国债",
        short_label="长利率债",
    ),
}

BOND_PRESETS: dict[str, BondPreset] = {
    "004155": BondPreset("004155", "中信保诚至泰中短债A", "short_credit", True),
    "007194": BondPreset("007194", "长城短债A", "short_credit", True),
    "001235": BondPreset("001235", "中银国有企业债A", "mid_long_credit", True, "含少量可转债敞口"),
    "007562": BondPreset("007562", "景顺长城景泰纯利债券A", "mid_long_credit", True),
    "015736": BondPreset("015736", "长盛盛裕纯债D", "mid_long_credit", True),
    "020082": BondPreset("020082", "易方达信用债债券D", "mid_long_credit", True),
    "007097": BondPreset("007097", "汇添富中债1-3年国开债A", "rate_1_3y", True),
    "006484": BondPreset("006484", "广发中债1-3年国开债指数A", "rate_1_3y", True),
    "400030": BondPreset("400030", "东方添益债券", "mid_long_credit", True),
    "003376": BondPreset("003376", "广发中债7-10年国开债指数A", "rate_long", True),
    "110008": BondPreset("110008", "易方达稳健收益债券B", "mid_long_credit", False, "含权二级债基（股票仓位~17%）"),
}

# Default 9 pure-bond user funds for quick /addpresets import.
DEFAULT_IMPORT_PRESETS: tuple[str, ...] = (
    "004155",
    "007194",
    "001235",
    "007562",
    "015736",
    "020082",
    "007097",
    "006484",
    "400030",
)


def get_bucket_meta(bucket: str) -> BucketMeta:
    """Return BucketMeta for a known bucket, falling back to mid_long_credit."""
    key = str(bucket or "").strip().lower()
    return BUCKETS.get(key, BUCKETS["mid_long_credit"])


def get_bond_preset(code: str) -> Optional[BondPreset]:
    """Return verified BondPreset for a fund code if present."""
    if not code:
        return None
    return BOND_PRESETS.get(str(code).strip())


def infer_bucket(
    name: Optional[str],
    fund_type: Optional[str] = None,
    benchmark_text: Optional[str] = None,
) -> str:
    """Infer bond style bucket from fund name, type, and benchmark description."""
    combined = " ".join(str(part or "") for part in (name, fund_type, benchmark_text))
    if any(kw in combined for kw in ("超短债", "中短债", "短债", "1年以下")):
        return "short_credit"

    if "亚债中国指数" in combined or "亚债基金中国指数" in combined:
        return "mid_long_rate"

    is_rate = any(kw in combined for kw in ("国开", "政金", "政策性金融债", "农发", "进出口", "国债", "利率"))
    if is_rate:
        if any(kw in combined for kw in ("7-10", "7年", "10年", "30年", "长期", "长债")):
            return "rate_long"
        if any(kw in combined for kw in ("1-3", "1-5", "3-5", "0-3", "中短")):
            return "rate_1_3y"

    return "mid_long_credit"
