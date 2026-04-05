# Directory Reorganisation Plan

## Current State (flat)

```
src/
├── rrt__apf.py
├── rrt_apf_enhanced.py
├── mpc_ctler.py
├── demo_enhanced.py
├── benchmark.py
├── benchmark.ipynb
├── benchmark.ipynb.bak
├── benchmark.ipynb.bak2
├── benchmark_results.json
├── diagnose_links.py
├── diagnose_plan.py
├── patch_notebook.py
├── patch2_notebook.py
├── patch_figures.py
├── patch_minmanip.py
├── benchmark_all_metrics.png
├── benchmark_flag_contribution.png
├── benchmark_radar.png
├── fig1_environments.png
├── fig2_success_ablation.png
├── fig3_kinematic_quality.png
├── fig4_trajectory_comparison.png
├── table1_highlight.png
└── __pycache__/
```

## Target State

```
robot_arm-master/
├── README.md                        ← project entry point
└── src/
    ├── planners/                    ← core algorithm modules
    │   ├── __init__.py
    │   ├── rrt_apf.py               (renamed from rrt__apf.py)
    │   └── rrt_apf_enhanced.py
    ├── controllers/                 ← low-level controllers (separate concern)
    │   └── mpc_ctler.py
    ├── benchmark/                   ← all benchmarking material
    │   ├── benchmark.py
    │   ├── benchmark.ipynb
    │   └── results/
    │       └── benchmark_results.json
    ├── figures/                     ← generated output images
    │   ├── benchmark_all_metrics.png
    │   ├── benchmark_flag_contribution.png
    │   ├── benchmark_radar.png
    │   ├── fig1_environments.png
    │   ├── fig2_success_ablation.png
    │   ├── fig3_kinematic_quality.png
    │   ├── fig4_trajectory_comparison.png
    │   └── table1_highlight.png
    ├── tools/                       ← diagnostic / dev utilities
    │   ├── diagnose_links.py
    │   └── diagnose_plan.py
    ├── scripts/                     ← one-shot patch scripts (archive, do not re-run)
    │   ├── patch_notebook.py
    │   ├── patch2_notebook.py
    │   ├── patch_figures.py
    │   └── patch_minmanip.py
    └── demo_enhanced.py             ← top-level entry point for GUI demo
```

## Files to Delete (safe to remove)

| File | Reason |
|------|--------|
| `benchmark.ipynb.bak` | Superseded backup |
| `benchmark.ipynb.bak2` | Superseded backup |
| `__pycache__/` | Auto-generated, not committed |

## Rename

| Old | New | Reason |
|-----|-----|--------|
| `rrt__apf.py` | `planners/rrt_apf.py` | Double underscore was unintentional; clean name |

## Import Changes Required After Move

Moving planners into `planners/` breaks existing imports. Apply these changes:

### demo_enhanced.py
```python
# before
from rrt_apf_enhanced import RRTStarAPFEnhanced
# after
from planners.rrt_apf_enhanced import RRTStarAPFEnhanced
```

### benchmark.py
```python
# before
from rrt__apf import RRTStarAPF
from rrt_apf_enhanced import RRTStarAPFEnhanced
# after
from planners.rrt_apf import RRTStarAPF
from planners.rrt_apf_enhanced import RRTStarAPFEnhanced
```

### benchmark.ipynb (cell-imports)
Same as benchmark.py above.

### planners/__init__.py (new file)
```python
from .rrt_apf import RRTStarAPF
from .rrt_apf_enhanced import RRTStarAPFEnhanced
```

## Migration Steps (in order)

1. Delete `.bak`, `.bak2`, `__pycache__`
2. Create `planners/`, `controllers/`, `benchmark/results/`, `figures/`, `tools/`, `scripts/`
3. Move files per target structure above
4. Rename `rrt__apf.py` → `planners/rrt_apf.py`
5. Create `planners/__init__.py`
6. Update imports in `demo_enhanced.py`, `benchmark.py`, `benchmark.ipynb`
7. Verify: `python demo_enhanced.py` and `python benchmark.py --help`
