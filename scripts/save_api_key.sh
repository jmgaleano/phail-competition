#!/usr/bin/env bash
set -euo pipefail

cfg_dir="$HOME/.config/positronic-platform"
cfg_file="$cfg_dir/config.json"

mkdir -p "$cfg_dir"
chmod 700 "$cfg_dir"

printf 'Paste your Positronic API key (hidden, then press Enter): '
IFS= read -rs api_key
printf '\n'

# Trim surrounding whitespace/newlines if any
api_key="$(printf '%s' "$api_key" | tr -d '\r\n' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
if [ -z "$api_key" ]; then
  echo "Error: empty key; nothing written." >&2
  exit 1
fi

umask 077
API_KEY="$api_key" python3 - "$cfg_file" <<'PY'
import json, os, sys
path = sys.argv[1]
data = {
    "platform_url": "https://platform.positronic.ro",
    "api_key": os.environ["API_KEY"],
}
with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
PY
unset api_key
chmod 600 "$cfg_file"
echo "Saved to $cfg_file (mode 600)."
