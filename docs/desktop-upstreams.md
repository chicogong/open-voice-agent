# Desktop Guide · Build 5 source inventory

**Build 8 desktop update.** [Assistant-first product direction and acceptance](assistant-build8.md) · [Nine upstream implementations and reuse decisions](assistant-research.md). Earlier entries retain their original scope.

Reviewed 2026-12-23 on Apple Silicon. This inventory supersedes the design-only status of the [Build 4 comparison](desktop-reuse.md). All four upstream snapshots contain MIT licenses. The four original notices are preserved verbatim in [THIRD_PARTY_NOTICES.txt](../companions/macos-overlay/THIRD_PARTY_NOTICES.txt), also copied into the app's Contents/Resources before signing.

## What shipped in the local candidate

| Project and inspected source | Reuse | Why this subset |
| --- | --- | --- |
| [Freefall · CommandBox.swift](https://github.com/walidboulanouar/freefall/blob/5eacc6ac6225f3ae2a6d122ddeb70dbf8dff1f9d/app/Sources/FreefallCore/CommandBox.swift#L72-L103) | Direct Swift excerpts for clamping, top placement and pointer display lookup, wrapped as PanelGeometry. | Keep the bar in the visible frame when summoned or when displays change. No shortcut registration or launcher code imported. |
| [OpenSkydive · DrawGeometry.swift](https://github.com/Anil-matcha/open-skydive/blob/ccca46659947037fbd21566807e83c683329b83c/app/Sources/OpenSkydiveCore/DrawGeometry.swift#L103-L162) | Direct Swift excerpts at lines 103–125 and 138–162, wrapped as ArrowGeometry. [Arrow.swift](../companions/macos-overlay/Guide/Arrow.swift) renders a curved pointer to the outside of the marker. | The drawing path remains click-through. This project credits Freefall. The overlapping geometry is imported once and both notices are retained. |
| [DiveSky · VoiceTurn.swift](https://github.com/pvasylets/DiveSky/blob/b47f58d1803210494dab5cf9ad069bfbcd09bb76/Sources/DiveSkyCore/VoiceTurn.swift#L61-L77) | Stop matcher, whole-phrase regex wrapper and whitespace canonicalization. Added a separate Mandarin rule and input length limit. | Whole utterances such as “please stop scrolling” can stop a session. Quoted text and questions containing “stop” remain ordinary input. These rules do not change speech onset detection. |
| [Opensky · bar-bounds.js](https://github.com/saadkamal/opensky/blob/841e939370745919cfcafa5df545ac159dd1b44d/app/bar-bounds.js#L1-L62) | Manual Swift adaptation in [Floating.swift](../companions/macos-overlay/Guide/Floating.swift), PanelAnchor. Preserve top center while resizing and remember the unclamped position after dragging. | Uses AppKit coordinates, native sizes and Freefall's clamping routine. No Electron process or JS runtime. |

[upstreams.json](../companions/macos-overlay/upstreams.json) records full Git object IDs, reviewed file paths, SHA-256 digests including each license, and exact extraction ranges. [Upstream.swift](../companions/macos-overlay/Guide/Upstream.swift) contains the extracted code under local namespaces. Formatting and edits belong in the integration files. The Opensky port is reviewed and tested manually. The verifier checks its input digest, not semantic equivalence of the translation.

## Scope of inspection

- Four independent depth-one main checkouts (Freefall 792 tracked files, OpenSkydive 449, DiveSky 135, Opensky 656). Origin HEAD matched the pinned revisions at inspection. Git object checks passed, no dirty files or submodule entries were present. The check covers fetched objects only.
- Freefall and OpenSkydive declare macOS 14 Swift packages and Python 3.11+ runtimes. DiveSky's package targets macOS 26. Only its isolated Foundation rules were built in this project's macOS 14 target. Opensky declares Electron and native/audio helpers. No new runtime dependencies, service keys, remote agents, models or update systems were added.
- Reviewed the selected source, project manifests and license texts. No upstream installer, app or build hook was run. This is not an audit of all upstream code, dependencies, assets or model licenses. No third-party logos, model weights or binaries were imported.
- The Build 4 AX executor, approval requirement, app selection, control restrictions, action cancellation and microphone defaults remain local. A stop phrase may discard work. It can never approve a plan.

## Reproduce and update

Normal builds are offline with respect to these four repositories. Clones are needed only for provenance checks or extraction. From the repository root, point REF at a directory containing the four clean checkouts. The local review used `~/.local/share/open-voice-agent/references`. To recreate in a new empty directory at the exact revisions, run the following.

```bash
cd companions/macos-overlay
export REF="$(mktemp -d)"
python3 - <<'PY'
import json, os, pathlib, subprocess
for pin in json.loads(pathlib.Path("upstreams.json").read_text()):
    repo = pin["repo"]
    dest = pathlib.Path(os.environ["REF"]) / repo.split("/")[1]
    dest.mkdir()
    def git(*args):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args], cwd=dest, check=True)
    git("init", "-q")
    git("remote", "add", "origin", f"https://github.com/{repo}.git")
    git("fetch", "--depth=1", "origin", pin["commit"])
    git("checkout", "--detach", "FETCH_HEAD")
PY
python3 Scripts/check-upstreams.py "$REF"
make guide
python3 Scripts/check-upstreams.py "$REF" --app .build/XiaoO.app
.build/XiaoO.app/Contents/MacOS/XiaoO --smoke
```

For updates, start in a fresh reference directory. Compare source, authors, license and dependency manifests against the pinned versions. Review each change before updating the manifest. Only then run the checker with `--write` to regenerate both the Swift excerpts and notices. Inspect the diff and retest geometry, stop commands, packaging and the [native acceptance cases](desktop-validation.md). The checker never downloads updates. Keep the old pins and notices with any binary built from them.
