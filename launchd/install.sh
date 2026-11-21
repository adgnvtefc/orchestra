#!/bin/sh
# Installs (or reinstalls) the gateway's LaunchAgent, so it starts at login and restarts if
# it stops. Safe to rerun after editing the plist. The plist says __HOME__ where your home
# folder goes (plists can't use ~); this fills it in. The gateway reads OMLX_API_KEY from
# this repo's .env, like every orchestra command.
set -eu
cd "$(dirname "$0")/.."
# Everything orchestra keeps (every recorded prompt and answer) is owner-only.
mkdir -p ~/.orchestra/orchestra-gateway ~/Library/LaunchAgents
chmod 700 ~/.orchestra
label=com.hanmo.orchestra-gateway
target=~/Library/LaunchAgents/"$label.plist"
sed "s|__HOME__|$HOME|g" "launchd/$label.plist" > "$target"
plutil -lint "$target" >/dev/null
launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$target"
echo "loaded $label: http://127.0.0.1:8001/health"
