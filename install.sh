#!/bin/sh
# Builds rimgup and installs it with its icon and menu entry.
#   ./install.sh              install into ~/.local (or $PREFIX)
#   ./install.sh --uninstall  remove those files; settings and models are kept
set -eu
cd "$(dirname "$0")"
prefix="${PREFIX:-$HOME/.local}"
bin="$prefix/bin/rimgup"
icon="$prefix/share/icons/hicolor/256x256/apps/rimgup.png"
entry="$prefix/share/applications/rimgup.desktop"

refresh() {
    if command -v update-desktop-database >/dev/null; then
        update-desktop-database -q "$prefix/share/applications" || true
    fi
}

if [ "${1:-}" = "--uninstall" ]; then
    rm -f "$bin" "$icon" "$entry"
    refresh
    echo "Removed rimgup. Settings and downloaded models are still in ${XDG_DATA_HOME:-$HOME/.local/share}/rimgup."
    exit 0
fi

cargo build --release --locked
install -Dm755 "${CARGO_TARGET_DIR:-target}/release/rimgup" "$bin"
install -Dm644 assets/icon.png "$icon"
# Use the full path, so the menu entry works even if the bin folder is not on PATH.
mkdir -p "$(dirname "$entry")"
sed "s|^Exec=rimgup|Exec=\"$bin\"|" assets/rimgup.desktop > "$entry"
chmod 644 "$entry"
refresh
echo "Installed $bin"
case ":$PATH:" in
    *":$prefix/bin:"*) ;;
    *) echo "Note: $prefix/bin is not on your PATH, so start rimgup from the app menu or by its full path." ;;
esac
