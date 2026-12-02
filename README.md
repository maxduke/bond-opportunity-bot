# 中国场外债券基金机会监控 Telegram Bot (V2)

独立运行的场外纯债基金机会评估与风险预警机器人，专为**非定投、分批/单笔闲钱配置与避险**设计。核心评分模型经 **2018–2026 年中债收益率曲线、银行间回购利率（FR/FDR）与 10 条纯债复权净值序列**严格 Point-in-Time 实证校验。

## 核心特性

- **V2 宏观利率+利差锚定评分（0–100）**：
  - **利率估值（40 分）**：对应久期桶中债国债收益率 3 年滚动分位（25 分）+ 1 年滚动分位（15 分）。
  - **票息与信用安全垫（35 分）**：Carry 利差 `基准收益率 - FDR007_MA20`（20 分）+ AAA 3Y 信用利差 `MTN_AAA_3Y - 国债3Y`（15 分）。
  - **利率均值回归（15 分）**：基准收益率相对 60 日均线偏离 `Yield - MA60`（15 分）。
  - **企稳防接飞刀（10 分）**：近 5 日复权净值企稳度（10 分）。
- **双安全阀**：
  - **防接飞刀封顶**：20 日基准利率急升 `> 15 bps` 或净值连跌且利率续升时，自动将 `STRONG`/`RARE` 封顶为 `MODERATE`。
  - **低噪音战术风险预警**：仅在利率急下过热、低估负 Carry 追高或信用利差极度压缩时触发（历史约 18.6% 交易日触发，可将未来 63 日大幅回撤概率从 41.8% 区分至 71.6%）。
- **四风格桶与含权识别**：自动区分 `short_credit`（锚定 1Y 国债）、`rate_1_3y`（3Y 国债）、`mid_long_credit`（5Y 国债）、`rate_long`（10Y 国债）；若基金披露股票仓位 `> 2%`（如二级债基 `110008`），会给出明确含权提示。
- **每日定时简报与智能巡检**：默认每交易日 `21:30`（上海时间，中债收盘曲线与场外基金当日净值均已公布后）自动检查，支持 `/briefing on|smart|off`，手动 `/bondcheck` 只更新展示观测、不推进告警基线。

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

## 实证验证与本地运行

完整实证数据报告见 [empirical_report.md](file:///home/maxduke/src/bond-opportunity-bot/docs/empirical_report.md)。

```bash
# 运行实证回测并更新报告
python scripts/analyze_bond_scoring.py --save-report docs/empirical_report.md

# 运行单元测试
pytest -v tests

# 本地启动 Bot
cp .env.example .env  # 填入 TELEGRAM_TOKEN 与 ADMIN_USER_ID，并将 DB_FILE 改为 data/bond_bot.db
python -m src.main
```

## Docker 部署与多架构镜像

仓库集成 GitHub Actions（[.github/workflows/ci.yml](file:///home/maxduke/src/bond-opportunity-bot/.github/workflows/ci.yml)），推送至 `main` 且测试通过后自动构建并推送 `linux/amd64` 与 `linux/arm64` 多架构镜像至 `ghcr.io/maxduke/bond-opportunity-bot:latest`：

```bash
mkdir -p data
sudo chown -R 10001:10001 data
chmod 700 data
cp .env.example .env  # 编辑配置
docker compose up -d --build  # 或在 docker-compose.yml 中切换为 image: ghcr.io/maxduke/bond-opportunity-bot:latest
```
