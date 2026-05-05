#!/bin/bash
# ============================================================
# A股投资助手 — macOS 定时任务配置脚本
# ============================================================
#
# 用法: bash scheduler.sh install   # 安装定时任务
#       bash scheduler.sh remove    # 移除定时任务
#       bash scheduler.sh status    # 查看状态
#       bash scheduler.sh run       # 立即执行一次
#
# 默认每个交易日 17:30 执行（收盘后数据基本就绪）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$(which python3)"
PLIST_LABEL="com.stocks.daily"
PLIST_PATH="$HOME/Library/LaunchAgents/${PLIST_LABEL}.plist"
LOG_DIR="$SCRIPT_DIR/logs"
HOUR=17
MINUTE=30

mkdir -p "$LOG_DIR"

case "${1:-help}" in
  install)
    echo "Installing launchd job: ${PLIST_LABEL}"
    cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${PLIST_LABEL}</string>

  <key>ProgramArguments</key>
  <array>
    <string>${PYTHON}</string>
    <string>${SCRIPT_DIR}/main.py</string>
    <string>--update-data</string>
  </array>

  <key>WorkingDirectory</key>
  <string>${SCRIPT_DIR}</string>

  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>${HOUR}</integer>
    <key>Minute</key>
    <integer>${MINUTE}</integer>
  </dict>

  <key>StandardOutPath</key>
  <string>${LOG_DIR}/stdout.log</string>

  <key>StandardErrorPath</key>
  <string>${LOG_DIR}/stderr.log</string>

  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/usr/local/bin:/usr/bin:/bin</string>
    <key>PYTHONPATH</key>
    <string>${SCRIPT_DIR}</string>
  </dict>
</dict>
</plist>
EOF
    launchctl load "$PLIST_PATH"
    echo "Installed. Will run daily at ${HOUR}:${MINUTE}."
    echo "Logs: ${LOG_DIR}/"
    ;;

  remove)
    echo "Removing launchd job: ${PLIST_LABEL}"
    launchctl unload "$PLIST_PATH" 2>/dev/null || true
    rm -f "$PLIST_PATH"
    echo "Removed."
    ;;

  status)
    launchctl list | grep "${PLIST_LABEL}" || echo "Job not installed."
    echo ""
    echo "Latest log:"
    tail -20 "${LOG_DIR}/stdout.log" 2>/dev/null || echo "(no log yet)"
    ;;

  run)
    echo "Running now..."
    cd "$SCRIPT_DIR"
    "$PYTHON" main.py --update-data
    ;;

  *)
    echo "Usage: bash scheduler.sh [install|remove|status|run]"
    ;;
esac
