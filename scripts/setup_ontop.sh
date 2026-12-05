#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ZIP="$ROOT/resources/tools/ontop/ontop-cli-5.5.0.zip"
ONTOP_ZIP="${ONTOP_ZIP:-$DEFAULT_ZIP}"
ONTOP_INSTALL_DIR="${ONTOP_INSTALL_DIR:-$ROOT/tools/ontop-cli}"
ONTOP_ENV_FILE="${ONTOP_ENV_FILE:-$ROOT/.env.ontop}"

if [ ! -f "$ONTOP_ZIP" ]; then
  cat >&2 <<EOF
Ontop CLI zip not found: $ONTOP_ZIP

Expected the vendored zip at:
  $DEFAULT_ZIP

Or set ONTOP_ZIP=/path/to/ontop-cli-*.zip before running this script.
EOF
  exit 1
fi

mkdir -p "$ONTOP_INSTALL_DIR"

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

unzip -q "$ONTOP_ZIP" -d "$tmp_dir"
ontop_cli="$(find "$tmp_dir" -type f -name ontop | head -n 1)"
if [ -z "$ontop_cli" ]; then
  echo "No 'ontop' launcher found inside $ONTOP_ZIP" >&2
  exit 1
fi

ontop_root="$(dirname "$ontop_cli")"
zip_name="$(basename "$ONTOP_ZIP")"
install_name="${zip_name%.zip}"
if [ "$(basename "$ontop_root")" != "$(basename "$tmp_dir")" ]; then
  install_name="$(basename "$ontop_root")"
fi
target_dir="$ONTOP_INSTALL_DIR/$install_name"

rm -rf "$target_dir"
mkdir -p "$target_dir"
if [ "$ontop_root" = "$tmp_dir" ]; then
  shopt -s dotglob nullglob
  mv "$tmp_dir"/* "$target_dir"/
  shopt -u dotglob nullglob
else
  rmdir "$target_dir"
  mv "$ontop_root" "$target_dir"
fi

target_cli="$target_dir/ontop"
chmod +x "$target_cli"

cat > "$ONTOP_ENV_FILE" <<EOF
export ONTOP_CLI_PATH="$target_cli"
EOF

cat <<EOF
Ontop CLI installed at:
  $target_cli

Environment file written:
  $ONTOP_ENV_FILE

Activate it with:
  source "$ONTOP_ENV_FILE"
EOF
