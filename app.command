#!/bin/zsh
set -e
cd "$(dirname "$0")"
if [[ -d "desktop/release/NUI Spatial Studio-darwin-arm64/NUI Spatial Studio.app" ]]; then
  open "desktop/release/NUI Spatial Studio-darwin-arm64/NUI Spatial Studio.app"
else
  npm --prefix desktop start
fi
