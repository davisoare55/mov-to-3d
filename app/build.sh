#!/bin/bash
set -eu
cd "$(dirname "$0")"
# Monta e confere ao lado; só depois troca com mv. O app aberto continua com o binário antigo até reabrir.
stage="$(mktemp -d "$PWD/.montagem.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
final="Track Anything 3D.app/Contents"
app="$stage/Track Anything 3D.app/Contents"
mkdir -p "$app/MacOS" "$final/MacOS"
mkdir -p "$app/Resources" "$final/Resources"
cp AppIcon.icns "$app/Resources/"
swiftc -parse-as-library -O -suppress-warnings Studio.swift -o "$app/MacOS/TrackAnything"
cat > "$app/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIconFile</key><string>AppIcon.icns</string>
<key>CFBundleExecutable</key><string>TrackAnything</string>
<key>CFBundleIdentifier</key><string>io.github.davisoare55.track-anything-3d</string>
<key>CFBundleName</key><string>Track Anything 3D</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>0.5.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
/usr/bin/plutil -insert TrackAnythingRoot -string "$(cd .. && pwd)" "$app/Info.plist"
codesign -s - --force "$stage/Track Anything 3D.app"
"$app/MacOS/TrackAnything" --check
mv -f "$app/MacOS/TrackAnything" "$final/MacOS/TrackAnything"
mv -f "$app/Resources/AppIcon.icns" "$final/Resources/"
mv -f "$app/Info.plist" "$final/Info.plist"
mkdir -p "$final/_CodeSignature"
mv -f "$app/_CodeSignature/CodeResources" "$final/_CodeSignature/CodeResources"
codesign --verify "Track Anything 3D.app"
