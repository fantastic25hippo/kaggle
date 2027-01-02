.PHONY: install install-pi-provider test kgrun-vm lint-sh lint-go

PREFIX ?= $(HOME)/.local
BIN_DIR ?= $(PREFIX)/bin
KGRUN_BIN ?= $(BIN_DIR)/kgrun
KGRUN_VM_BIN ?= $(BIN_DIR)/kgrun-vm

install:
	mkdir -p "$(BIN_DIR)"
	go build -ldflags="-X 'github.com/fantastic25hippo/kaggle/internal/config.InstalledConfigsDir=$(CURDIR)/configs'" -o "$(KGRUN_BIN)" ./cmd/kgrun
	chmod 0755 "$(KGRUN_BIN)"
	test -x "$(KGRUN_BIN)"
	("$(KGRUN_BIN)" 2>&1 || true) | grep -q "kgrun"
	$(MAKE) kgrun-vm
	test -x "$(KGRUN_VM_BIN)"
	"$(KGRUN_VM_BIN)" version | grep -q "kgrun-vm"

kgrun-vm:
	mkdir -p "$(BIN_DIR)"
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o "$(KGRUN_VM_BIN)" ./cmd/kgrun-vm
	chmod 0755 "$(KGRUN_VM_BIN)"

install-pi-provider: install
	"$(KGRUN_BIN)" models sync-pi

test:
	go test -race ./... && go vet ./...

lint-sh:
	@command -v shellcheck >/dev/null 2>&1 || { echo "error: shellcheck not found in PATH (install via 'sudo apt-get install shellcheck' or 'brew install shellcheck')" >&2; exit 1; }
	@set -eu; \
	files="$$(git ls-files '*.sh')"; \
	if [ -z "$$files" ]; then echo "error: no tracked .sh files found" >&2; exit 1; fi; \
	printf '%s\n' "$$files" | while IFS= read -r f; do \
		[ -n "$$f" ] || continue; \
		bash -n "$$f"; \
		shellcheck "$$f"; \
	done

lint-go:
	@command -v golangci-lint >/dev/null 2>&1 || { echo "error: golangci-lint not found in PATH (install from https://golangci-lint.run/docs/welcome/install/)" >&2; exit 1; }
	golangci-lint config verify
	golangci-lint run ./...
