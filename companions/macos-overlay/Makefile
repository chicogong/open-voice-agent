.PHONY: build clean

BIN := .build/ova-overlay

build:
	@mkdir -p .build
	swiftc -O -framework AppKit -framework Foundation Sources/Canvas.swift Sources/OvaOverlay.swift -o $(BIN)
	@echo "Built $(BIN)"

clean:
	rm -rf .build

APP := .build/XiaoO.app
.PHONY: guide run smoke

guide: $(APP)/Contents/MacOS/XiaoO

$(APP)/Contents/MacOS/XiaoO: Makefile THIRD_PARTY_NOTICES.txt Guide/Info.plist Sources/Canvas.swift $(wildcard Guide/*.swift) ../../docs/assets/xiao-o-mascot.svg
	@mkdir -p $(APP)/Contents/MacOS $(APP)/Contents/Resources
	cp THIRD_PARTY_NOTICES.txt $(APP)/Contents/Resources/
	cp Guide/Info.plist $(APP)/Contents/
	sed '/<feMerge>/,/<\/feMerge>/d' ../../docs/assets/xiao-o-mascot.svg > $(APP)/Contents/Resources/xiao-o-mascot.svg
	swiftc -target $$(uname -m)-apple-macos14.0 -O Sources/Canvas.swift Guide/*.swift -o $(APP)/Contents/MacOS/XiaoO
	codesign --force --sign - $(APP)

run: guide
	OVA_GUIDE_PYTHON="$(abspath ../../.venv/bin/python)" $(APP)/Contents/MacOS/XiaoO

smoke: guide
	OVA_GUIDE_PYTHON="$(abspath ../../.venv/bin/python)" $(APP)/Contents/MacOS/XiaoO --smoke

.PHONY: smoke-external
smoke-external:
	@mkdir -p .build/test
	swiftc Tests/Fixture.swift -o .build/test/Fixture
	swiftc -target $$(uname -m)-apple-macos14.0 Sources/Canvas.swift $(filter-out Guide/Smoke.swift,$(wildcard Guide/*.swift)) Tests/External.swift -o .build/test/External
	.build/test/External --smoke

.PHONY: test-trace trace-summary
test-trace:
	@mkdir -p .build/test
	swiftc Guide/Diagnostics.swift Tests/TraceTest.swift -o .build/test/Trace
	.build/test/Trace

trace-summary:
	python3 Scripts/trace-summary.py
