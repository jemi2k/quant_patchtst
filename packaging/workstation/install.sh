#!/bin/sh
# Install an extracted release for the current user. A previous version is preserved.
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
target=${1:-"${XDG_DATA_HOME:-$HOME/.local/share}/quant-workstation-0.4.0"}
case "$target" in /*) ;; *) echo 'Use an absolute installation path.' >&2; exit 2;; esac
if [ -e "$target" ]; then echo "Destination already exists: $target" >&2; exit 1; fi
mkdir -p "$(dirname -- "$target")"
tmp=$(mktemp -d "$(dirname -- "$target")/.quant-install-XXXXXX")
cp -a "$src/." "$tmp/"
mv -T "$tmp" "$target"
apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$apps"
desktop_path=$(printf '%s' "$target/quant-workstation" | sed 's/[\\"$`]/\\&/g; s/%/%%/g')
printf '[Desktop Entry]\nType=Application\nName=Quant Futures Workstation\nExec="%s"\nTerminal=false\nCategories=Science;Finance;\n' "$desktop_path" > "$apps/quant-workstation.desktop"
printf '%s\n' "$target/quant-workstation"
