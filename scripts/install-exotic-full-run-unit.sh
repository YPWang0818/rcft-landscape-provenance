#!/usr/bin/env bash
# Write (and enable, on request) a systemd --user unit that runs scripts/exotic-full-run.sh and survives reboots.  Nothing is
# started unless --start is given; without --enable the unit is only written.
#
#   scripts/install-exotic-full-run-unit.sh [--name NAME] [--memory-max SIZE] [--enable] [--start] [--dry-run] [-- DRIVER OPTIONS...]
#
#   --name NAME        unit name (default exotic-full-run)
#   --memory-max SIZE  MemoryMax of the unit's cgroup, all processes together (default 90G)
#   --enable           systemctl --user enable the unit (it then starts at boot; without a login session only with lingering:
#                      loginctl enable-linger $USER, which needs the administrator's consent on most servers)
#   --start            also start it now
#   --dry-run          print the unit and do nothing else
#   -- OPTIONS         passed to the driver, e.g. -- --jobs 3 --mem-gb 28 --python /path/to/python
#
# The unit: Type=simple, Restart=on-failure (a killed or crashed driver is restarted after 10 minutes; the driver resumes from
# logs/exotic/run/status and the checkpoints), KillMode=control-group (stopping the unit stops every process of the run),
# MemoryMax for the whole run, Nice=10.  Watch it with: systemctl --user status NAME; journalctl --user -u NAME;
# tail -f logs/exotic/run/driver.log.  Stop it with: systemctl --user stop NAME (the next start resumes).
set -eu

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME=exotic-full-run
MEMMAX=90G
ENABLE=0
START=0
DRY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --name) NAME="$2"; shift 2 ;;
        --memory-max) MEMMAX="$2"; shift 2 ;;
        --enable) ENABLE=1; shift ;;
        --start) START=1; shift ;;
        --dry-run) DRY=1; shift ;;
        --) shift; break ;;
        -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
        *) echo "unknown option $1 (driver options go after --)" >&2; exit 2 ;;
    esac
done
ARGS=""
for a in "$@"; do ARGS="$ARGS $(printf '%q' "$a")"; done

DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT="$DIR/$NAME.service"
TEXT=$(cat <<EOF
[Unit]
Description=Full verification run of voaclass.exotic (scripts/exotic-full-run.sh)
After=default.target
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=$REPO
ExecStart=/usr/bin/env bash $REPO/scripts/exotic-full-run.sh$ARGS
Restart=on-failure
RestartSec=600
KillMode=control-group
TimeoutStopSec=60
MemoryMax=$MEMMAX
Nice=10

[Install]
WantedBy=default.target
EOF
)
if [ "$DRY" = 1 ]; then
    echo "# $UNIT (not written)"
    echo "$TEXT"
    exit 0
fi
mkdir -p "$DIR"
echo "$TEXT" > "$UNIT"
echo "wrote $UNIT"
systemctl --user daemon-reload
if [ "$ENABLE" = 1 ]; then
    systemctl --user enable "$NAME.service"
    if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo no)" != yes ]; then
        echo "note: lingering is off for $USER: the unit starts at boot only after a login (loginctl enable-linger $USER)"
    fi
fi
if [ "$START" = 1 ]; then
    systemctl --user start "$NAME.service"
    systemctl --user --no-pager status "$NAME.service" | head -5
else
    echo "not started; start it with: systemctl --user start $NAME.service"
fi
