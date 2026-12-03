# Tested runtime constraints

`macos-arm64-py312.txt` records the full installed runtime dependency versions used for the clean-install check on Apple Silicon with Python 3.12. It is a platform-specific constraints file, not a universal lock or a promise of compatibility on other Python versions.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints/macos-arm64-py312.txt
python -m pip check
```

Other platforms should start with `requirements.txt`; the existing Linux CI installs the CPU Torch wheel separately. The clean-install check used a new environment and separate source directory, but reused the local pinned model cache. It therefore validates installation and inference, not an uncached model download. See `docs/clean-install-validation.json`.
