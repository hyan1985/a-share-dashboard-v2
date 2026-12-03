#!/bin/bash
# 每日数据管线：拉数据 → 生成看板 → 推 GitHub
set -euo pipefail
cd "$(dirname "$0")"
set -a
. "$HOME/.config/a-share-dashboard/env"
set +a

echo "[$(date '+%F %T')] pull-guba"
# GitHub Actions 每天 20:10 抓当天股吧、推到 guba-data 分支；这里取回来。
# CI 的 schedule 常晚十几分钟，所以最多等 15 分钟再放弃；
# 真拿不到就退回本地自己抓（fetch 里会试 VPS / 直连 / Fastlink 三条出口）。
python3 tools/pull_guba.py --wait 900 || echo "（没拉到 CI 抓的股吧，后面自己抓）"

echo "[$(date '+%F %T')] fetch"
python3 -m src.cli fetch

echo "[$(date '+%F %T')] run"
python3 -m src.cli run

# 只推生成物，不推 data/（太大，且已 gitignore）
echo "[$(date '+%F %T')] push"
git add -A output/ 2>/dev/null || true
if git diff --cached --quiet; then
  echo "无变化，跳过提交"
else
  git -c user.name="mac-mini" -c user.email="mac-mini@local" \
      commit -m "chore: 每日数据 $(date '+%F %T')"
  # 到 github 的直连经常抖（HTTP2 framing / 直接连不上）。挨个换姿势试，
  # 全失败也不让整轮报错——提交已经落地，第二天会顺带推上去。
  git push origin main \
    || git -c http.version=HTTP/1.1 push origin main \
    || git -c http.version=HTTP/1.1 -c http.proxy=http://127.0.0.1:7890 push origin main \
    || echo "⚠ 三次都推失败，等下次运行顺带推"
fi
echo "[$(date '+%F %T')] done"
