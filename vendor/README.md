# TEM-view hackathon files

Copyright © 2026 Roberto dos Reis. The following files are unchanged from
[Advanced-EM/TEM-view-hackathon-2026 at 8cc3755](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc).
The [hackathon licence](LICENSE.md) covers participants and follow-up work through 31 December 2027.

| Here | Upstream | Used by |
| --- | --- | --- |
| `temview_kit/` | `kit/temview_kit/`, including the driver and simulator patch | Plugin, simulator studies and alignment scorer |
| `scorers/align_3_8/` | `challenges/02-auto-alignment/` (evaluator and baseline) | Challenge 3.8 |
| `scorers/score_analysis.py` | `challenges/03-analysis-ground-truth/score_analysis.py` | `omnimic.evaluate` |
| `TEMVIEW_COMMIT` | `TEMVIEW_COMMIT` | Simulator version reference |

Our adapter `kit/temview_kit.py` lets the evaluator find the same kit as the plugin
and locates the downloaded simulator before timing begins.

The [TEM-view simulator](https://github.com/Advanced-EM/TEM-view/tree/54f8bba11a448ea0872020695580ede2923d27b8)
is downloaded separately at the pinned commit. Its software is under
[PolyForm Noncommercial 1.0.0](https://github.com/Advanced-EM/TEM-view/blob/54f8bba11a448ea0872020695580ede2923d27b8/LICENSE).
