"""Entrypoint for Bond Opportunity Bot."""

from __future__ import annotations

import logging
from datetime import time
from zoneinfo import ZoneInfo

from telegram import BotCommand, BotCommandScopeAllPrivateChats, MenuButtonCommands
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, filters

from .bond_data import wait_for_refreshes
from .config import ADMIN_USER_ID, BRIEFING_TIMES_STR, INTRADAY_TIME, TELEGRAM_TOKEN, log_config, validate_config
from .database import db_close, db_init
from .handlers import (
    add_bond_command,
    add_presets_command,
    add_whitelist_command,
    bond_callback,
    briefing_command,
    check_bond_command,
    del_whitelist_command,
    delete_rule_command,
    help_command,
    list_rules_command,
    list_whitelist_command,
    macro_command,
    refresh_cache_command,
    start_command,
    threshold_command,
    toggle_rule_command,
)
from .jobs import daily_briefing_job, intraday_briefing_job
from .market import async_check_calendar_coverage

logger = logging.getLogger(__name__)
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


async def _notify_calendar_coverage_if_needed(bot) -> None:
    cal_warning = await async_check_calendar_coverage(warn_days=30)
    if cal_warning:
        logger.warning("%s", cal_warning)
        if ADMIN_USER_ID is not None:
            try:
                await bot.send_message(chat_id=ADMIN_USER_ID, text=cal_warning)
            except Exception as exc:
                logger.warning("发送日历覆盖预警给管理员失败: %s", exc)


async def weekly_calendar_check_job(context) -> None:
    """Periodically check trading calendar coverage on long-running containers."""
    await _notify_calendar_coverage_if_needed(context.bot)


async def post_init(application: Application) -> None:
    commands = [
        BotCommand("start", "开始使用债基机会 Bot"),
        BotCommand("help", "查看命令帮助"),
        BotCommand("macro", "中债曲线与信用利差全景"),
        BotCommand("briefing", "开关每日简报 (on/smart/off)"),
        BotCommand("addbond", "添加债券基金监控"),
        BotCommand("addpresets", "一键导入9只纯债预设"),
        BotCommand("bondlist", "查看监控规则卡片"),
        BotCommand("bondcheck", "查询评分摘要"),
        BotCommand("bondon", "恢复监控: ID"),
        BotCommand("bondoff", "暂停监控: ID"),
        BotCommand("delbond", "删除监控: ID"),
        BotCommand("bondthreshold", "修改告警阈值: ID 分数"),
    ]
    await application.bot.set_my_commands(commands)
    await application.bot.set_my_commands(commands, scope=BotCommandScopeAllPrivateChats())
    try:
        await application.bot.set_chat_menu_button(menu_button=MenuButtonCommands())
    except Exception as exc:
        logger.warning("设置命令菜单按钮失败: %s", exc)

    await _notify_calendar_coverage_if_needed(application.bot)

    logger.info("Bond Opportunity Bot 初始化完成。")


async def error_handler(update: object, context) -> None:
    logger.error("未捕获异常: %s", context.error, exc_info=context.error)


async def post_shutdown(application: Application) -> None:
    await wait_for_refreshes()
    db_close()


def _command(name: str, callback) -> CommandHandler:
    return CommandHandler(name, callback, filters=filters.UpdateType.MESSAGE)


def main() -> None:
    validate_config()
    log_config()
    db_init()

    application = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    application.add_error_handler(error_handler)
    application.add_handlers(
        [
            CallbackQueryHandler(bond_callback, pattern=r"^(bond:|briefing:)"),
            _command("start", start_command),
            _command("help", help_command),
            _command("macro", macro_command),
            _command("briefing", briefing_command),
            _command("addbond", add_bond_command),
            _command("addpresets", add_presets_command),
            _command("bondlist", list_rules_command),
            _command("bondcheck", check_bond_command),
            _command("bondon", toggle_rule_command),
            _command("bondoff", toggle_rule_command),
            _command("delbond", delete_rule_command),
            _command("bondthreshold", threshold_command),
            _command("add_w", add_whitelist_command),
            _command("del_w", del_whitelist_command),
            _command("list_w", list_whitelist_command),
            _command("refresh", refresh_cache_command),
        ]
    )

    job_queue = application.job_queue
    scheduled = []
    for raw in BRIEFING_TIMES_STR.split(","):
        t_str = raw.strip()
        if not t_str:
            continue
        try:
            hh, mm = map(int, t_str.split(":"))
            briefing_time = time(hh, mm, tzinfo=SHANGHAI_TZ)
            job_queue.run_daily(
                daily_briefing_job,
                time=briefing_time,
                name=f"bond_daily_briefing_{t_str}",
            )
            scheduled.append(t_str)
        except Exception as exc:
            logger.error("无效简报时间 %r: %s", t_str, exc)

    if INTRADAY_TIME and scheduled:
        job_queue.run_daily(
            intraday_briefing_job,
            time=time.fromisoformat(INTRADAY_TIME).replace(tzinfo=SHANGHAI_TZ),
            name="bond_intraday_review",
        )
        logger.info("已注册盘中风险复核 (Asia/Shanghai): %s", INTRADAY_TIME)

    job_queue.run_repeating(
        weekly_calendar_check_job,
        interval=7 * 86400,
        first=7 * 86400,
        name="bond_weekly_calendar_check",
    )

    logger.info("已注册每日简报时间 (Asia/Shanghai): %s", scheduled or "无")
    application.run_polling()


if __name__ == "__main__":
    main()
