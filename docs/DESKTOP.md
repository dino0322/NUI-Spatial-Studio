# Desktop app

Follow the repository README to install Python dependencies, download runtime assets and build the frontend. With that Python environment activated, run `npm ci --prefix desktop` and `npm start --prefix desktop` from the repository root.

`NUI_PYTHON` overrides the interpreter; `NUI_PROJECT_ROOT` overrides the project location. Without overrides, the launcher uses the active virtualenv/conda environment or the project `.venv`, then Python on PATH.

`npm run package --prefix desktop` creates a local macOS arm64 Electron bundle. It records the selected project and interpreter paths. Python, checkpoints and the project remain external dependencies; rebuild after moving them. This is not a standalone distributable installer.
