# Offline study

Run from the repository root after installing OmniMic and running
`omnimic download`. These scripts have access to simulator truth and are
separate from the scored entry.

```sh
python challenges/3.8/study/readings38.py collect 1-50 readings.json
python challenges/3.8/study/readings38.py fit readings.json
FINAL=1 python challenges/3.8/study/study38.py 101-150 ablation
python challenges/3.8/study/summary38.py ablation/study-101.json
```

The fit writes `readings38.json` in the working directory. It only uses
noiseless readings on the standard film. The entry and ablations read the
shipped table beside `submission.py`, leaving it unchanged during refitting.
The original [freeze hashes](../results/frozen.sha) refer to the scripts
before packaging. The table still has that SHA-1.

Omit `FINAL=1` for the wider development sweep (use seeds 1–16). The
other-film condition requires `FILM2` pointing to a separate TEM-view copy
with a different carbon film. The standard run skips that condition.
