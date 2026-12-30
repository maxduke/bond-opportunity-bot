# 中国场外债券基金机会监控 Telegram Bot (V2)

独立运行的场外纯债基金机会评估与风险预警机器人，专为**非定投、单笔闲钱配置与避险**设计。核心评分模型经 **2018–2026 年中债收益率曲线、银行间回购利率（FR/FDR）与 10 条纯债复权净值序列**严格 Point-in-Time 实证校验。

## 核心特性

- **V2 宏观利率+利差锚定评分（0–100）**：
  - **利率估值（40 分）**：对应久期桶中债国债收益率 3 年滚动分位（25 分）+ 1 年滚动分位（15 分）。
  - **票息与信用安全垫（35 分）**：Carry 利差 `基准收益率 - FDR007_MA20`（20 分）+ AAA 3Y 信用利差 `MTN_AAA_3Y - 国债3Y`（15 分）。
  - **利率均值回归（15 分）**：基准收益率相对 60 日均线偏离 `Yield - MA60`（15 分）。
  - **企稳防接飞刀（10 分）**：近 5 日复权净值企稳度（10 分）。
- **双安全阀与资格/时效校验**：
  - **单笔配置提醒**：默认 45 分。数据齐全、纯债资格已确认、分数与有效等级达标且无风险时显示「🟢适合配置」，未达标显示「⚪观望」。防追高或防接飞刀触发时优先显示「🔴暂缓买入」，不提示补仓或卖出。
  - **防接飞刀**：20 日基准利率上行超过 15 BP，或近 5 日复权净值跌幅超过 0.20% 且同期利率上行超过 2 BP，所有分数均拦截。保留原有高分评级封顶。
  - **旧规则升级**：首次启动新版时，若 `BOND_ALERT_THRESHOLD` 为 45 或未设置，旧 60 分规则一次性改为 45（含手动设为 60 的规则），其他分数保留。若使用其他环境阈值，已有规则保持原值。此后可用 `/bondthreshold <id> <分数>` 单独调整。
  - **原模型历史研究**（非新门槛业绩）：防追高包括利率急下过热、低估负 Carry 追高或信用利差极度压缩。按 **T+1 可成交收盘净值** 与有效「基金 × 交易日」口径回测（2019–2026）：约 `18.6%` 样本触发预警，可将未来 63 日回撤超 1 倍月波的概率从 `44.3%` 区分至 `75.7%`；`STRONG+ (>=75，无飞刀)` 单笔建仓未来 1 年年化 `5.53%`（全样本 `4.12%`，`+141 bps`），63 日胜率 `93.0%`（`RARE` 全样本仅占 `1.6%` 且含 2020-09/10 熊尾二次探底，详见 [empirical_report.md](docs/empirical_report.md)）。
- **风格桶与动态三态资格**：自动区分 `short_credit`（锚定 1Y 国债）、`rate_1_3y`（3Y 国债）、`mid_long_credit` 和 `mid_long_rate`（均为 5Y 国债，后者用于华夏亚债中国指数等中长利率债）、`rate_long`（10Y 国债）。每次评估根据基金类型、已校验预设和最新持仓披露判断资格，只有确认适用纯债模型的基金参与纯债入场提醒。
- **每日定时简报与时效保护**：默认每交易日 `22:00`（上海时间）自动检查，超长简报按条分页，支持 `/briefing on|smart|off`。缺失当日净值或所需曲线观测的规则标为「待更新」，保留原告警基线。延迟行情和可重试的网络错误可触发一次晚间补查，自动跳过当天已收到有效简报的规则。手动 `/bondcheck` 按中债 17:30 发布时点选择应有数据的交易日，只更新展示观测。
- **稳健性**：所有上游请求均设连接与读取超时，回购接口偶发超时自动降级使用近 7 日缓存并标注缓存日期，交易日历与行情拉取脱离事件循环，启动时检查跨年日历覆盖并提前通知管理员。

## 机器人命令

- `/start` / `/help` — 快速上手与帮助
- `/macro` — 中债 1Y/3Y/5Y/10Y/30Y 国债收益率、FDR007 与 AAA 信用利差全景
- `/addpresets` — 一键导入 9 只已校验纯债预设（`004155`、`007194`、`001235`、`007562`、`015736`、`020082`、`007097`、`006484`、`400030`）
- `/addbond <代码> [风格桶] [阈值]` — 添加任意 6 位场外债基监控
- `/bondlist` — 分页浏览规则卡片，快捷查分/明细/启停/删除
- `/bondcheck [id]` — 手动查询单个或全部启用规则评分
- `/bondon <id>` / `/bondoff <id>` — 恢复 / 暂停规则
- `/bondthreshold <id> <分数>` — 修改规则告警阈值（0–100）
- `/delbond <id>` — 确认后删除规则及历史快照
- `/briefing on|smart|off` — 切换每日简报模式
- 管理员命令：`/add_w <uid>`、`/del_w <uid>`、`/list_w`、`/refresh`

## 14:50 申购参考

交易日上海时间 14:50 复核上个交易日的正式评分。用默认 CFETS 国债和 AAA 中票曲线、当日 FDR007 及上期净值 RSI、5 日复权涨跌复核追高和接飞刀风险。国债变动以中债上个交易日日终为参照，包含来源口径差异。消息分别标明曲线时间。盘中不重算买入分数，不使用期货调整评级，也不写入正式行情、评分、告警基线或晚间补查状态。

- `/briefing on` 每日发送，按类型合并，展开上期达标和新增风险的基金。
- `/briefing smart` 仅在上期有符合当前阈值、有效等级且无风险的纯债基金，或出现新增风险原因时发送。已在晚间告警缓冲区内的原因不重复提醒。晚间仍独立判断正式信号。
- `/briefing off` 关闭两次推送。全局可设 `INTRADAY_BRIEFING_TIME=14:50`（13:00–14:59），留空仅关闭盘中复核。`DAILY_BRIEFING_TIMES` 留空则全部关闭。15:00 起停止发送盘中消息。

无上个交易日有效纯债快照的基金不参与复核。必要行情缺失、日期不符或任一曲线标注时间滞后超过 30 分钟时，不判断新增风险。此时仍向每日订阅者及有上期达标基金的智能订阅者说明复核未完成。

## 盘中评分研究

独立脚本使用默认 9 只基金和 60 分阈值，结果保存在 `data/intraday/`。它不读取用户规则、不发送 Telegram 消息，也不更新生产数据库。首次使用会下载多年数据，建议提前跑一次历史回放预热缓存。

```bash
# 事后回放，单独统计
python scripts/analyze_intraday_scoring.py replay 2026-12-14 --at 14:50
python scripts/analyze_intraday_scoring.py compare --mode replay --day 2026-12-14
python scripts/analyze_intraday_scoring.py report --mode replay

# 实采，每次调用采一轮。可分别安排在上海时间 14:45、14:50 和 14:55
python scripts/analyze_intraday_scoring.py capture --contract 2703

# 当晚 22:00 对照，净值未齐时可在 22:45 再跑一次
python scripts/analyze_intraday_scoring.py compare
python scripts/analyze_intraday_scoring.py report --at 14:50
```

- 命令可交给定时任务调用，默认不注册任务。`--contract` 是可选的中金所季度合约年月，示例为 2027 年 3 月，换月需手动调整。省略则不采期货。
- 实采用 CFETS 默认曲线，保留原始响应、本机接收时间和行情标注时间。国债、AAA 中票可能不同步，时间差仅表示接口标注的滞后。指定分钟的历史曲线可能经过补写，仅供回放。
- 试算沿用 V2 模型，使用当日 FDR007 和上一交易日的净值指标。缺关键曲线或当日 FDR007 时停止试算。国开债和期货仅供观察。日终对照使用当日中债曲线和正式净值，缺数据的基金排除并记录原因。
- 每轮保留 `inputs.json`、冻结的 `estimate.json` 和按时间命名的对照报告。连续采样时，报告中的 `inverse_direction` 比较 5 年、10 年期货同合约价格变化与对应国债从盘中到日终的收益率差是否反向，走平记为空。该差值包含不同来源的口径差异。
- `report` 默认汇总 14:50，按日选该分钟首份已有对照的试算和最新一次补查，另列估算 58～62 分区间。样本数按基金日计，误达标和漏达标只统计模型阈值，不包含持仓资格、用户阈值或告警去重。

## 实证验证与本地运行

完整实证数据报告见 [empirical_report.md](docs/empirical_report.md)。

```bash
# 运行实证回测并更新报告
python scripts/analyze_bond_scoring.py --save-report docs/empirical_report.md

# 运行单元测试
pytest -v tests

# 本地启动 Bot（程序会自动加载项目根目录 .env，但不覆盖已有进程环境变量）
cp .env.example .env  # 填入 TELEGRAM_TOKEN 与 ADMIN_USER_ID，并将 DB_FILE 改为 data/bond_bot.db
python -m src.main
```

## Docker 部署与多架构镜像

仓库已配置 `.dockerignore` 排除 `.env` 与 `data/`，并集成 GitHub Actions（[.github/workflows/ci.yml](.github/workflows/ci.yml)），推送至 `main` 且测试通过后自动构建并推送 `linux/amd64` 与 `linux/arm64` 多架构镜像至 `ghcr.io/maxduke/bond-opportunity-bot:latest`：

```bash
mkdir -p data
sudo chown -R 10001:10001 data
chmod 700 data
cp .env.example .env  # 编辑配置
docker compose up -d --build  # 或在 docker-compose.yml 中切换为 image: ghcr.io/maxduke/bond-opportunity-bot:latest
```
