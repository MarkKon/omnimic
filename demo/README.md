# Try OmniMic

From the repository root, run `demo/fetch.sh` to cache the weights and simulator.
With Node.js 20 available, `uv run --frozen --extra mcp python demo/check.py` tests the tools through a local MCP client.
Run `demo/start.sh` for one Claude Code session with the plugin. Open the live view with `/omnimic-live`.

## Prompts

- Estimate the blur in images/crystal_blurred_noisy.png. Restore it and compare with images/crystal_true.png.
- Outline the outer membrane of the bacterium in images/bacterium_cryo_em.png.
- Start the simulated microscope and take a picture of graphene. Read the lens errors, correct them and take another picture at the same magnification.

The tools write files to `omnimic_results/` beside the input. Claude can see previews.
See the [plugin guide](../plugin/README.md) for desktop setup.

## Images

| File | What | Source and licence | Seen in training? |
|---|---|---|---|
| `crystal_blurred_noisy.png`, `crystal_true.png` | simulated crystal, with 2 px blur and 12 counts per pixel added; the original to compare | our own simulation | no, validation set |
| `bacterium_cryo_em.png` | bacterium, cryo-EM | [TileBac](https://huggingface.co/datasets/LynnMass/tilebac-ULDM-benchmark-dataset), MIT | no, validation montage |
| `sem_surface.png` | SEM image | [NFFA-EUROPE](https://doi.org/10.23728/b2share.19cc2afd23e34b92b36a1dfd0113a89f), CC BY 4.0, cropped | no, held out |
