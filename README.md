# OmniMic

One 27.5-million-parameter model reads microscope images, restores missing detail and helps align a simulated electron microscope.

| Give it | Ask for |
|---|---|
| A noisy micrograph | Blur and noise estimates, a restored image or a repair inside a mask |
| A crystal or a bacterial cell | Defect locations, a lattice measurement or a membrane outline |
| Three Ronchigrams | Ten lens errors to guide a simulated probe correction |

**Submissions:** [3.8 Autonomous alignment](challenges/3.8/) ([video](https://youtu.be/0Sv7bsCgRzo), [report](report/report.pdf)) · [1.9 TEM and diffraction analysis](challenges/1.9/) ([report](challenges/1.9/report/report.pdf)) · [1.20 Atomic distances](challenges/1.20/) ([report](challenges/1.20/report/report.pdf))

## Quick start

Use Git, [uv](https://docs.astral.sh/uv/) (tested with 0.11.28) and Python 3.12 or newer (uv can supply Python 3.13).
Only the simulator needs Node.js 20 or newer. A CPU is enough. Run these commands in bash or zsh.

```bash
git clone https://github.com/MarkKon/omnimic.git
cd omnimic
uv run --frozen --extra mcp omnimic describe_image demo/images/crystal_blurred_noisy.png --json
source .venv/bin/activate
```

Look for `blur.sigma_px` near **1.9**. We applied a 2-pixel blur to this simulated crystal.
The first image call downloads the float32 checkpoint (110,155,715 bytes) and metrics (5,575 bytes).
The locked Python wheels total about 226 MB on Apple Silicon with Python 3.13. Package sizes vary by platform, especially PyTorch.
Run `omnimic download` to also cache TEM-view (the source tree is about 149 MB before compression, only the runtime is kept).
Downloads go under `~/.cache/omnimic`. See [offline use](plugin/README.md#downloads).

## Command line

From the repository root with the environment above active, try a real cryo-EM image.

```bash
omnimic outline_regions demo/images/bacterium_cryo_em.png --what bacteria
omnimic --help
```

Open the mask and overlay in `demo/images/omnimic_results/`. Inputs stay unchanged.

## HTTP API

Run `omnimic serve` in the activated shell. In another terminal, ask the server to open an image relative to its working directory.

```bash
curl -fsS http://127.0.0.1:8000/describe_image -H 'Content-Type: application/json' -d '{"image":"demo/images/crystal_blurred_noisy.png"}'
```

`GET /` lists the 14 tools. Other local processes can call them with your file permissions. Stop the server with Ctrl+C.

## MCP server

Choose one setup. Use absolute image paths when working outside the repository. Ask “Estimate the blur in demo/images/crystal_blurred_noisy.png with OmniMic.”

### Claude Code

```bash
claude mcp add --transport stdio omnimic -- "$PWD/.venv/bin/python" "$PWD/plugin/server/server.py"
claude
```

### Claude Desktop

In Settings → Developer → Edit Config, merge this into `claude_desktop_config.json`.
Replace both occurrences of `/absolute/path/omnimic` with the output of `pwd`, then restart Claude Desktop.

```json
{
  "mcpServers": {
    "omnimic": {
      "command": "/absolute/path/omnimic/.venv/bin/python",
      "args": ["/absolute/path/omnimic/plugin/server/server.py"]
    }
  }
}
```

### Other MCP clients

Choose stdio transport. Use the same command and single argument as above. The client starts this process.

```bash
"$PWD/.venv/bin/python" "$PWD/plugin/server/server.py"
```

## Claude plugin

For a single session with the live view, run the following from the repository root. Skip the separate MCP registration.

```bash
demo/start.sh
```

Type `/omnimic-live` and choose **Open demo image**. See [demo prompts](demo/README.md) and [persistent installation](plugin/README.md).
Inference runs locally. Claude receives tool results and image previews.

## Reproduce challenge 3.8

With Node.js available and the environment active, run the official scorer on a short set of seeds.

```bash
omnimic download
python challenges/3.8/run.py --seeds 1-10
```

These ten seeds overlap calibration. To repeat the reported evaluation, replace `1-10` with `151-200`.
The [controller](challenges/3.8/) combines calibrated model readings for STEM and uses TEM-view’s fit for the first rough TEM focus step.

## Results and limits

- **98.8/100** for simulated alignment versus 46.9 for the public baseline. One run of the official scorer on our seeds 151–200, 50 episodes per half (STEM 100, TEM 97.5). The organisers’ secret seeds remain unscored here.
- **1.53 pm** mean atomic column position error with eight-orientation averaging on 100 simulated In₂Se₃ test images.
- **0.950 F1** for defect predictions combined over eight orientations on ten full real WSe₂ test images, without WSe₂ labels in training. The adaptive sparse sampling study fine-tuned copies on five labelled images per selection.

The STEM controller scored **9** on another carbon film and **0** with realistic noise. We have only aligned a simulator.
Use instrument metadata for scale. Restored detail can be invented. Never treat repaired pixels as measurements.
See [results and protocols](docs/results.md) and the [model card](MODEL_CARD.md).

## Repository and credits

- [Model and tasks](src/omnimic/) · [training](docs/training.md) · [tests](tests/)
- [Tools](plugin/) · [examples](demo/) · [alignment](challenges/3.8/) · [report](report/) · [film](film/)
- Jasper De Landsheere, Leonard Galustian and Konstantin Mark, Heid Lab, TU Wien. Built for [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/).
- [Data and software credits](THIRD_PARTY.md). TEM-view is under PolyForm Noncommercial.

Our code and weights are under the [MIT licence](LICENSE). Third-party files in `vendor/`, the TEM-view simulator and the datasets keep their own licences.
