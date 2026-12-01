#!/bin/bash
# 每日数据管线：拉数据 → 生成看板 → 推 GitHub
set -euo pipefail
cd "$(dirname "$0")"
set -a
. "$HOME/.config/a-share-dashboard/env"
set +a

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
  git push origin main
fi
echo "[$(date '+%F %T')] done"
