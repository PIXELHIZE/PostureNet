#!/usr/bin/env bash
set -euo pipefail

project="$(cd "$(dirname "$0")/.." && pwd)"
output="${1:-$project/release}"
output="$(mkdir -p "$output" && cd "$output" && pwd)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT

cp "$project/launcher/main.go" "$scratch/main.go"
cp -R "$project/dist" "$scratch/dist"
notices="$scratch/dist/notices"
mkdir -p "$notices"
cp "$(go env GOROOT)/LICENSE" "$notices/go.txt"

for package in react react-dom scheduler; do
  cp "$project/node_modules/$package/LICENSE" "$notices/$package.txt"
done
curl -fsSL https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/LICENSE -o "$notices/mediapipe.txt"
curl -fsSL https://raw.githubusercontent.com/microsoft/onnxruntime/main/LICENSE -o "$notices/onnxruntime.txt"
curl -fsSL https://raw.githubusercontent.com/microsoft/onnxruntime/main/ThirdPartyNotices.txt -o "$notices/onnxruntime-dependencies.txt"

build_launcher() {
  CGO_ENABLED=0 GOOS="$1" GOARCH="$2" go build -trimpath -ldflags="-s -w" -o "$3" "$scratch/main.go"
}

build_launcher windows amd64 "$output/PostureNet-Windows-x64.exe" &
windows_build=$!

mkdir "$scratch/PostureNet"
build_launcher darwin arm64 "$scratch/arm64" &
mac_arm_build=$!
build_launcher darwin amd64 "$scratch/amd64" &
mac_intel_build=$!
wait "$windows_build"
wait "$mac_arm_build"
wait "$mac_intel_build"

lipo -create "$scratch/arm64" "$scratch/amd64" -output "$scratch/PostureNet/PostureNet"
chmod +x "$scratch/PostureNet/PostureNet"
codesign --force --sign - "$scratch/PostureNet/PostureNet"

cat > "$scratch/PostureNet/PostureNet.command" <<'RUNNER'
#!/bin/sh
cd "$(dirname "$0")" || exit 1
exec ./PostureNet "$@"
RUNNER
chmod +x "$scratch/PostureNet/PostureNet.command"

ditto -c -k --keepParent "$scratch/PostureNet" "$output/PostureNet-macOS.zip"
(
  cd "$output"
  shasum -a 256 PostureNet-macOS.zip PostureNet-Windows-x64.exe > SHA256SUMS.txt
)
