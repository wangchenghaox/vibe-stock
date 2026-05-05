#!/bin/bash
# 数据更新定时任务

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"

case "$1" in
  daily)
    cd "$SCRIPT_DIR"
    uv run python update_data_incremental.py >> "$LOG_DIR/daily_update.log" 2>&1
    ;;

  weekly)
    cd "$SCRIPT_DIR"
    uv run python fetch_baostock.py >> "$LOG_DIR/weekly_update.log" 2>&1
    ;;

  monthly)
    cd "$SCRIPT_DIR"
    END_DATE=$(date -v-1d +%Y-%m-%d)
    uv run python train.py --start 2023-01-01 --end "$END_DATE" --forward-days 10 \
      --output scoring/models/lgbm_baostock.txt >> "$LOG_DIR/monthly_train.log" 2>&1
    ;;

  install)
    PLIST_DAILY="$HOME/Library/LaunchAgents/com.stocks.daily.plist"
    PLIST_WEEKLY="$HOME/Library/LaunchAgents/com.stocks.weekly.plist"
    PLIST_MONTHLY="$HOME/Library/LaunchAgents/com.stocks.monthly.plist"

    cat > "$PLIST_DAILY" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.stocks.daily</string>
    <key>ProgramArguments</key>
    <array>
        <string>$SCRIPT_DIR/scheduler_update.sh</string>
        <string>daily</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Hour</key>
        <integer>17</integer>
        <key>Minute</key>
        <integer>30</integer>
    </dict>
</dict>
</plist>
EOF

    cat > "$PLIST_WEEKLY" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.stocks.weekly</string>
    <key>ProgramArguments</key>
    <array>
        <string>$SCRIPT_DIR/scheduler_update.sh</string>
        <string>weekly</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Weekday</key>
        <integer>0</integer>
        <key>Hour</key>
        <integer>0</integer>
    </dict>
</dict>
</plist>
EOF

    cat > "$PLIST_MONTHLY" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.stocks.monthly</string>
    <key>ProgramArguments</key>
    <array>
        <string>$SCRIPT_DIR/scheduler_update.sh</string>
        <string>monthly</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Day</key>
        <integer>1</integer>
        <key>Hour</key>
        <integer>2</integer>
    </dict>
</dict>
</plist>
EOF

    launchctl load "$PLIST_DAILY"
    launchctl load "$PLIST_WEEKLY"
    launchctl load "$PLIST_MONTHLY"
    echo "定时任务已安装"
    ;;

  status)
    launchctl list | grep com.stocks
    ;;

  *)
    echo "用法: $0 {daily|weekly|monthly|install|status}"
    exit 1
    ;;
esac
