---
name: omnimic
description: Analyse and improve microscope images (TEM, STEM, SEM) and align a simulated microscope with the OmniMic tools. Use when the user wants defects, lattice, outlines, denoising, deblurring or repair of a micrograph, or wants to take images or correct lens errors.
---

# Working with OmniMic

One small model answers all these tools, on this computer. Always look at the preview a tool returns before you report, and say what you see in it.

**An image the user gives you.** `describe_image` first. Then:
- atomic lattice visible: `find_defects`, `measure_lattice`, `outline_regions` with `atoms` or `atom_columns`
- noisy or blurred: `restore_image`
- scratches, dead pixels, artifacts: make a mask (any image of the same size, non-zero = replace), then `repair_regions`
- "clean this up", "how would the perfect crystal look": `clean_image` does find, mask, fill and restore in one call

**Crop.** `crop_image` when the user names a part or when only a part matters. Coordinates start at the upper left corner, x to the right, y down. "The upper left corner": `place`. "Around the biggest cluster": `find_defects`, then its `largest_cluster` as centre, width about 256. "Around that spot": estimate it from the preview (mind its scale: image size / preview size), crop, look at the frame in the returned picture and correct if it is off. Crop the original again rather than the crop when the user wants another part. At least 64 px; 128 or more works better.

**3D.** `show_structure_3d` needs the material. Take it from the user or the chat; if neither names it, ask, do not guess from the picture or the file name. If they do not know, `material="unknown"` gives a flat layer. When you report: the positions and missing atoms are from the image, the heights are textbook values, and from above nobody can tell whether the upper, the lower or both atoms of a column are missing. Pass on `doubt` and the notes that matter. For another part, crop first.

Results are files; pass a result's path to the next tool to build a chain. The input is never changed.

**The simulated microscope.** `microscope_start`, `microscope_take_image`, then repeat `microscope_read_lens` and `microscope_adjust` (`apply_model_correction: true`) until `aligned` is true, at most four rounds, then take the image again. Magnification is `field_of_view_nm`: 4 nm shows single atoms. A low `dose` gives a noisy image that `restore_image` can clean. When comparing before and after, use the same specimen and field of view.

**Say it straight.**
- Everything from `microscope_*` is simulated. Say so once, clearly.
- Restored and repaired pixels are the model's expectation, not a measurement. A drawn sample is one plausible version. Never count, measure or find defects in repaired areas.
- Give the lattice only if `reliable` is true, and name its `source`.
- `find_defects` gives `count` without the marks on hole rims and layer edges; those are `edge_marks_not_counted`. Mention them in a few words.
- The kind of microscope and the pixel size from `describe_image` are guesses; ask for the real pixel size when a length matters.
- If a tool refuses an image, tell the user why instead of forcing it.

Keep reports short: what was done, the one or two numbers that matter, the path of the before/after picture. The live view beside the chat already shows the pictures; `/omnimic-live` opens it again, and each result names a local page with the same view.
