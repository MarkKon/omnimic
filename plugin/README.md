# OmniMic for Claude

One small microscopy model as 14 tools for Claude, running on your own computer (Apple GPU, CUDA or CPU). Claude receives results and image previews.

| Tool | What it does |
|---|---|
| `describe_image` | estimates kind of microscope, blur, noise, pixel size; detects an atomic lattice |
| `crop_image` | cuts out a part, by box, centre or words ("upper left"); keeps values, pixel size and position |
| `show_structure_3d` | 3D model of a single-layer crystal (WSe2, WS2, MoS2, MoSe2, graphene, hBN) with its missing atoms, and an xyz file. Positions come from the image, heights from the known material, which you name; turn it with the mouse on the live page |
| `find_defects` | missing and wrong atoms: count, positions, overlay; marks on hole rims and layer edges are listed apart |
| `repair_regions` | replaces defects or a given mask by what the surroundings suggest |
| `restore_image` | removes noise and blur |
| `clean_image` | all of the above in one chain, four pictures |
| `outline_regions` | atoms, atom columns, bacteria, basal lamina, chip defects, steel phases |
| `measure_lattice` | unit cell, checked against the image |
| `read_lens_errors` | ten lens errors from three Ronchigram files |
| `microscope_start`, `_take_image`, `_read_lens`, `_adjust` | a **simulated** microscope that Claude aligns with the model |

The released checkpoint supports the image examples in [demo](../demo/README.md). Steel outlines require separate weights trained on steel.

## Install

Use [uv](https://docs.astral.sh/uv/) and Git. Only simulation requires Node.js 20 or newer. From the repository root, `demo/start.sh` loads the plugin for one session.
For persistent installation in Claude Code, run

```bash
claude plugin marketplace add ./
claude plugin install omnimic@omnimic
```

Open a new local session in the repository. The plugin uses its own Python environment. If the first launch times out, try `MCP_TIMEOUT=900000 claude`.
The [main guide](../README.md) includes setup for the CLI, HTTP and stdio MCP. Choose one Claude integration to avoid duplicate tools.

## Downloads

The first image tool fetches the [release](https://github.com/MarkKon/omnimic/releases/tag/v1.0) into `~/.cache/omnimic/weights/core-1` and verifies both files with SHA-256.
The simulator uses a separate cache at `~/.cache/omnimic/TEM-view-54f8bba`.
Run `demo/fetch.sh` while online to populate both. The simulator kit applies its patch on first use and needs a writable copy.
For offline use, prepare the Python environment beforehand and point these variables at trusted local directories if you keep files elsewhere.

```bash
export OMNIMIC_WEIGHTS="$HOME/.cache/omnimic/weights/core-1"
export TEMVIEW_ROOT="$HOME/.cache/omnimic/TEM-view-54f8bba"
```

`OMNIMIC_WEIGHTS` overrides all entries in `weights.json`. A custom directory needs `model.pt` and `metrics.json`.
Only load checkpoints you trust. To mirror the release, set `OMNIMIC_BASE_URL` to a directory URL with those files. The expected hashes stay fixed.

## Local interfaces

**CLI.** `omnimic --help` lists the tools, `omnimic find_defects --help` the options of one. In a terminal you get readable text; with `--json`, or in a pipe, JSON: `omnimic describe_image demo/images/crystal_blurred_noisy.png | jq .blur.sigma_px`. Errors go to stderr; the exit code is 1 for a failed tool and 2 for a wrong command. The `microscope_*` commands need a running `omnimic serve`, because the microscope has to live on between them.

**API.** `curl localhost:8000` lists every tool with its arguments. Call one with `POST /<tool>` and a JSON object (up to 64 KiB). Relative paths start at the folder in which the server was started. Errors are `{"error": "..."}`: 400 no valid JSON object, 404 unknown tool, 422 wrong arguments or an image the tool cannot use, 500 a fault in OmniMic. The server listens on this computer only and refuses web pages, but any program on it can call the tools with your file permissions. All callers share one simulated microscope.

## The window in the desktop app

1. Install with the two Claude commands above, in a terminal. This adds the plugin to your own Claude settings, for every folder.
2. Quit and reopen the app. In the **Code** tab start a new **local** session (not cloud, SSH or WSL) and choose the folder `demo/` of this repository, or any folder with images.
3. Type `/omnimic-live`. The window opens beside the chat with **Open demo image** and **Start microscope**. It also opens by itself at the first OmniMic call. If it is closed, type `/omnimic-live` again.
4. The buttons write a short request into the chat, and Claude does the work. If Claude asks for permission, allow the OmniMic tools.

**Pick up a change:** the plugin is read from this folder. Start a new session; for a change in the window alone, `/reload-plugins` is enough. **Uninstall:** `claude plugin uninstall omnimic@omnimic`, then `claude plugin marketplace remove omnimic`. **Tools missing?** The app must find `uv` and `node`: check both in a new terminal, then restart the app. **New version not picked up?** `claude plugin marketplace update omnimic`, then `claude plugin update omnimic@omnimic`.

**Live view in the terminal.** Opens beside the chat at the first tool call (window of 144 columns or more); `/omnimic-live` brings it back. A simpler view is a page on 127.0.0.1 (`OMNIMIC_LIVE_PORT`, default 8765).

**Results** go to `omnimic_results/` next to the input: 32-bit tif in the units of the input, png, csv. Inputs are never changed.

**Simulator:** TEM-view by R. dos Reis, PolyForm Noncommercial licence, downloaded separately. Its images are labelled as simulated everywhere.
