#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

APP_NAME="FishTankRL"
APP_TITLE="Fish Tank RL"
OUTPUT_PATH=""
OPEN_ON_COMPLETE="0"
PYTHON=""
ICON_SOURCE=""
DEFAULT_ARGS=""

usage() {
  cat <<'EOF'
Usage: ./scripts/build_macos_app.sh [options]

Build a native macOS .app bundle for Fish Tank RL.

Options:
  --app-name <name>      Bundle name (default: FishTankRL)
  --app-title <title>    Window title used by launcher (default: Fish Tank RL)
  --output <path>        Output .app path (default: <project>/build/<app-name>.app)
  --python <path>        Python executable to run (default: project .venv python if present)
  --icon <path>          Optional .icns file used as Finder icon
  --args <args>          Optional default args passed on app launch
                        (example: "--prey 24 --predators 4 --food 80")
  --open                  Open the app in Finder after building
  --help                 Show this message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --app-name)
      APP_NAME="${2:?Missing --app-name value}"
      shift 2
      ;;
    --app-title)
      APP_TITLE="${2:?Missing --app-title value}"
      shift 2
      ;;
    --output)
      OUTPUT_PATH="${2:?Missing --output value}"
      shift 2
      ;;
    --python)
      PYTHON="${2:?Missing --python value}"
      shift 2
      ;;
    --icon)
      ICON_SOURCE="${2:?Missing --icon value}"
      shift 2
      ;;
    --args)
      DEFAULT_ARGS="${2:?Missing --args value}"
      shift 2
      ;;
    --open)
      OPEN_ON_COMPLETE="1"
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${OUTPUT_PATH}" ]]; then
  OUTPUT_PATH="${PROJECT_ROOT}/build/${APP_NAME}.app"
fi

if [[ "$OUTPUT_PATH" != *.app ]]; then
  OUTPUT_PATH="${OUTPUT_PATH%/}/${APP_NAME}.app"
fi

if [[ -n "$ICON_SOURCE" && ! -f "$ICON_SOURCE" ]]; then
  echo "Icon file not found: $ICON_SOURCE"
  exit 1
fi

if [[ -z "$PYTHON" ]]; then
  if [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    PYTHON="$PROJECT_ROOT/.venv/bin/python"
  elif [[ -x "$PROJECT_ROOT/.venv/bin/python3" ]]; then
    PYTHON="$PROJECT_ROOT/.venv/bin/python3"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
  else
    echo "No Python executable found. Install Python 3.11+ or pass --python explicitly."
    exit 1
  fi
fi

if [[ ! -x "$PYTHON" ]]; then
  echo "Python path is not executable: $PYTHON"
  exit 1
fi

if [[ ! -f "$PROJECT_ROOT/pyproject.toml" ]]; then
  echo "Could not find project root at $PROJECT_ROOT"
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT_PATH")"
rm -rf "$OUTPUT_PATH"
mkdir -p "$OUTPUT_PATH/Contents/MacOS" "$OUTPUT_PATH/Contents/Resources"

INFO_PLIST="$OUTPUT_PATH/Contents/Info.plist"
LAUNCHER="$OUTPUT_PATH/Contents/MacOS/FishTankRL"
RES_ARGS="$OUTPUT_PATH/Contents/Resources/launcher_args"
ICON_BUNDLE_ENTRY=""

if [[ -n "$ICON_SOURCE" ]]; then
  cp "$ICON_SOURCE" "$OUTPUT_PATH/Contents/Resources/AppIcon.icns"
  ICON_BUNDLE_ENTRY=$'  <key>CFBundleIconFile</key>\n  <string>AppIcon</string>\n'
fi

cat > "$INFO_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDisplayName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleExecutable</key>
  <string>FishTankRL</string>
  <key>CFBundleIdentifier</key>
  <string>com.fishtankrl.desktop</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>LSApplicationCategoryType</key>
  <string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key>
  <true/>
${ICON_BUNDLE_ENTRY}
  <key>NSPrincipalClass</key>
  <string>NSApplication</string>
</dict>
</plist>
EOF

DEFAULT_ARGS_ESCAPED="${DEFAULT_ARGS//\\/\\\\}"
DEFAULT_ARGS_ESCAPED="${DEFAULT_ARGS_ESCAPED//\"/\\\"}"

cat > "$RES_ARGS" <<EOF
${DEFAULT_ARGS_ESCAPED}
EOF

cat > "$LAUNCHER" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="@PROJECT_ROOT@"
APP_TITLE="@APP_TITLE@"
PYTHON="@PYTHON@"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGS_FILE="$SCRIPT_DIR/../Resources/launcher_args"

if [[ -z "$PYTHON" ]]; then
  if [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    PYTHON="$PROJECT_ROOT/.venv/bin/python"
  elif [[ -x "$PROJECT_ROOT/.venv/bin/python3" ]]; then
    PYTHON="$PROJECT_ROOT/.venv/bin/python3"
  else
    PYTHON="$(command -v python3 || true)"
  fi
fi

if [[ -z "$PYTHON" || ! -x "$PYTHON" ]]; then
  if command -v osascript >/dev/null 2>&1; then
    osascript -e 'display alert "Python not found" message "Install Python 3 and re-open Fish Tank RL."'
  else
    echo "Python not found."
  fi
  exit 1
fi

DEFAULT_ARGS=()
read -r -a DEFAULT_ARGS < "$ARGS_FILE" || true
if [[ "$#" -gt 0 ]]; then
  exec "$PYTHON" -m fish_tank.desktop --title "$APP_TITLE" "$@"
fi

if [[ -s "$ARGS_FILE" ]]; then
  exec "$PYTHON" -m fish_tank.desktop --title "$APP_TITLE" "${DEFAULT_ARGS[@]}"
else
  exec "$PYTHON" -m fish_tank.desktop --title "$APP_TITLE"
fi
EOF

sed -e "s|@PROJECT_ROOT@|$PROJECT_ROOT|g" \
  -e "s|@APP_TITLE@|$APP_TITLE|g" \
  -e "s|@PYTHON@|$PYTHON|g" \
  "$LAUNCHER" > "$LAUNCHER.tmp"
mv "$LAUNCHER.tmp" "$LAUNCHER"
chmod +x "$LAUNCHER"

printf 'APPL????\n' > "$OUTPUT_PATH/Contents/PkgInfo"

echo "Built app bundle: $OUTPUT_PATH"
echo "Double-click this file in Finder to run:"
echo "$OUTPUT_PATH"
if [[ -n "$ICON_SOURCE" ]]; then
  echo "Finder icon loaded from: $ICON_SOURCE"
fi

if [[ "$OPEN_ON_COMPLETE" == "1" ]]; then
  if command -v open >/dev/null 2>&1; then
    if ! open "$OUTPUT_PATH"; then
      echo "Could not auto-open the app bundle in this environment."
      echo "Open it manually from Finder at:"
      echo "  $OUTPUT_PATH"
    fi
  else
    echo "Note: 'open' command not available. Launch manually from Finder."
  fi
fi
