# macOS desktop app

Open `desktop/release/NUI Spatial Studio-darwin-arm64/NUI Spatial Studio.app`, or double-click `app.command` in the project root.

This Apple Silicon macOS app uses an Electron window with native menus and no browser address bar. It starts its own loopback Python service on a free port and terminates that process group on quit. Camera access is requested when starting the webcam.

The app currently depends on this project folder, its checkpoints and the existing `/opt/homebrew/anaconda3/envs/cvmax26/bin/python`. It is not a portable bundle of the Python environment and models. Moving the project requires rebuilding (or setting NUI_PROJECT_ROOT); NUI_PYTHON can override the Python path.

Rebuild after desktop code changes:

```sh
npm --prefix frontend run build
npm --prefix desktop install
npm --prefix desktop run package
```

The frontend and checkpoints are read from the project at runtime. Logs: `runs/logs/desktop-backend.log`.

Verified 2026-12-07: packaged app launches, starts its backend and renders the photo/space interface. Live webcam permission and real-hand gesture accuracy have not been verified in the packaged app.

## Wider field (2026-12-07)
After unfolding, the scene occupies 74% of the workspace width and 65vh. The particle transition automatically loads the full Gaussian scene; manual particle mode remains in the overflow menu. Portrait and landscape scenes are fit without initial aspect cropping. Orbit is limited to ±0.45 radians and zoom to 0.6–1.6 because single-view geometry has unseen regions. Original-mode reconstruction input now retains up to 1536 pixels on its longest side (anime remains 512). Existing generated scenes need regeneration for the higher-resolution input. Build and interaction tests pass; native rendering/FPS of this wider-field change still needs visual verification.
