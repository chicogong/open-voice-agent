.PHONY: build clean

BIN := .build/ova-overlay

build:
	@mkdir -p .build
	swiftc -O -framework AppKit -framework Foundation Sources/OvaOverlay.swift -o $(BIN)
	@echo "Built $(BIN)"

clean:
	rm -rf .build
