# Grievances

- 2026-12-26: Offline `go test ./...` overwrote `$XDG_RUNTIME_DIR/kgrun.url` with a mock loopback URL, blocking PR5 live pre-flight; fixed by isolating `KAGGLE_JUPYTER_URL`/`KGRUN_URL_FILE`/`XDG_RUNTIME_DIR` in test helpers.
