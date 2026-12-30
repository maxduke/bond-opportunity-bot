"""Environment-driven configuration for Bond Opportunity Bot."""

from __future__ import annotations

import logging
import math
import os
import re
import sys
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
for _noisy in ("httpx", "telegram.ext", "apscheduler"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(dotenv_path: Path) -> None:
    """Populate unset environment variables from a local .env file without overriding process env."""
    try:
        if not dotenv_path.is_file():
            return
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            os.environ.setdefault(key, val)
    except OSError as exc:
        logger.warning("读取 .env 文件失败 (%s): %s", dotenv_path, exc)


_load_dotenv(PROJECT_ROOT / ".env")

_CONFIG_PARSE_ERRORS: list[str] = []
_ASCII_INT_RE = re.compile(r"^[+-]?[0-9]+$")


def _parse_int(name: str, default: int | None) -> int | None:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip()
    if not value:
        return default
    if not _ASCII_INT_RE.fullmatch(value):
        _CONFIG_PARSE_ERRORS.append(f"{name} 必须是 ASCII 整数，当前值: {raw!r}")
        return default
    return int(value)


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip()
    if not value:
        return default
    if not value.isascii():
        _CONFIG_PARSE_ERRORS.append(f"{name} 必须是 ASCII 数字，当前值: {raw!r}")
        return default
    try:
        num = float(value)
    except ValueError:
        _CONFIG_PARSE_ERRORS.append(f"{name} 必须是数字，当前值: {raw!r}")
        return default
    if not math.isfinite(num):
        _CONFIG_PARSE_ERRORS.append(f"{name} 必须是有限数字，当前值: {raw!r}")
        return default
    return num


TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
ADMIN_USER_ID = _parse_int("ADMIN_USER_ID", None)
DB_FILE = os.getenv("DB_FILE", str(PROJECT_ROOT / "data" / "bond_bot.db")).strip()

BRIEFING_TIMES_STR = os.getenv("DAILY_BRIEFING_TIMES", "22:00").strip()
INTRADAY_TIME = os.getenv("INTRADAY_BRIEFING_TIME", "14:50").strip() if BRIEFING_TIMES_STR else ""
BOND_ALERT_THRESHOLD = _parse_float("BOND_ALERT_THRESHOLD", 60.0)
DATA_CACHE_TTL_HOURS = _parse_float("DATA_CACHE_TTL_HOURS", 6.0)
# Covers 8–11 calendar-day Spring Festival / National Day breaks while still expiring >=14 day gaps.
REPO_CACHE_MAX_AGE_DAYS = 13
MACRO_BACKFILL_YEARS = _parse_int("MACRO_BACKFILL_YEARS", 4) or 4
FETCH_RETRY_ATTEMPTS = _parse_int("FETCH_RETRY_ATTEMPTS", 3) or 3
FETCH_RETRY_DELAY_SECONDS = _parse_float("FETCH_RETRY_DELAY_SECONDS", 3.0)
AKSHARE_CALL_TIMEOUT_SECONDS = _parse_float("AKSHARE_CALL_TIMEOUT_SECONDS", 25.0)
_PARSED_STALE_RETRY = _parse_int("STALE_RETRY_DELAY_SECONDS", 2700)
STALE_RETRY_DELAY_SECONDS = 2700 if _PARSED_STALE_RETRY is None else _PARSED_STALE_RETRY

OPPORTUNITY_LEVEL_LABELS = {
    "NEUTRAL": "观望",
    "WATCH": "留意",
    "MODERATE": "可分批买",
    "STRONG": "重点加配",
    "RARE": "高位分批",
}

OPPORTUNITY_LEVEL_ACTIONS = {
    "NEUTRAL": "债市当前偏贵，已有份额继续拿着，新钱先不急着买",
    "WATCH": "价格回到合理区，可以开始留意回调后的买点",
    "MODERATE": "性价比不错、安全垫较厚，适合把闲钱分批买入",
    "STRONG": "历史胜率较高的买点区间，适合重点加配",
    "RARE": "估值处于历史高位区（长期划算，但短期波动仍可能较大，宜分批勿一把梭）",
}


def validate_config() -> None:
    """Validate mandatory runtime environment configuration."""
    errors = list(_CONFIG_PARSE_ERRORS)
    if not TELEGRAM_TOKEN:
        errors.append("缺少必需的环境变量 TELEGRAM_TOKEN")
    if ADMIN_USER_ID is None:
        errors.append("缺少必需的环境变量 ADMIN_USER_ID")
    if INTRADAY_TIME and not re.fullmatch(r"1[34]:[0-5][0-9]", INTRADAY_TIME):
        errors.append("INTRADAY_BRIEFING_TIME 应为 13:00–14:59 或留空")
    if DATA_CACHE_TTL_HOURS < 0:
        errors.append("DATA_CACHE_TTL_HOURS 不能为负数")
    if not (0.0 <= BOND_ALERT_THRESHOLD <= 100.0):
        errors.append("BOND_ALERT_THRESHOLD 必须在 0–100 之间")
    if MACRO_BACKFILL_YEARS < 1:
        errors.append("MACRO_BACKFILL_YEARS 必须 >= 1")
    if STALE_RETRY_DELAY_SECONDS < 0:
        errors.append("STALE_RETRY_DELAY_SECONDS 不能为负数")
    if errors:
        for err in errors:
            logger.critical("配置错误: %s", err)
        sys.exit(1)


def log_config() -> None:
    """Log sanitized startup configuration."""
    logger.info("DB_FILE=%s", DB_FILE)
    logger.info(
        "DAILY_BRIEFING_TIMES=%r, BOND_ALERT_THRESHOLD=%.1f, DATA_CACHE_TTL_HOURS=%.1f, MACRO_BACKFILL_YEARS=%d",
        BRIEFING_TIMES_STR,
        BOND_ALERT_THRESHOLD,
        DATA_CACHE_TTL_HOURS,
        MACRO_BACKFILL_YEARS,
    )
