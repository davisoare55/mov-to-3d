#!/bin/bash
set -eu
cd "$(dirname "$0")"
# Monta e confere ao lado; só depois troca com mv. O app aberto continua com o binário antigo até reabrir.
stage="$(mktemp -d "$PWD/.montagem.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
final="MOV to 3D.app/Contents"
app="$stage/MOV to 3D.app/Contents"
mkdir -p "$app/MacOS" "$final/MacOS"
mkdir -p "$app/Resources" "$final/Resources"
cp AppIcon.icns "$app/Resources/"
swiftc -parse-as-library -target arm64-apple-macosx15.0 -O -suppress-warnings Studio.swift BundleBootstrap.swift -o "$app/MacOS/MOVto3D"
cat > "$app/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleDevelopmentRegion</key><string>en</string>
<key>CFBundleLocalizations</key><array><string>en</string><string>pt</string><string>pt-BR</string></array>
<key>CFBundleIconFile</key><string>AppIcon.icns</string>
<key>CFBundleExecutable</key><string>MOVto3D</string>
<key>CFBundleIdentifier</key><string>io.github.davisoare55.mov-to-3d</string>
<key>CFBundleName</key><string>MOV.3D</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>6</string>
<key>CFBundleShortVersionString</key><string>0.5.0</string>
<key>LSMinimumSystemVersion</key><string>15.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
/usr/bin/plutil -insert MOVto3DRoot -string "$(cd .. && pwd)" "$app/Info.plist"
codesign -s - --force "$stage/MOV to 3D.app"
MOV_TO_3D_CHECK_LANGUAGE=en "$app/MacOS/MOVto3D" -AppleLanguages '(en-US)' --check
MOV_TO_3D_CHECK_LANGUAGE=pt "$app/MacOS/MOVto3D" -AppleLanguages '(pt-BR)' --check
mv -f "$app/MacOS/MOVto3D" "$final/MacOS/MOVto3D"
mv -f "$app/Resources/AppIcon.icns" "$final/Resources/"
mv -f "$app/Info.plist" "$final/Info.plist"
mkdir -p "$final/_CodeSignature"
mv -f "$app/_CodeSignature/CodeResources" "$final/_CodeSignature/CodeResources"
codesign --verify "MOV to 3D.app"
