"""
patch_figures.py
Modifies benchmark.ipynb:
  1. Add RANDOM_SEED=42 to cell-params
  2. Add np.random.seed() at start of cell-benchmark
  3. Append Section 6 cells: Fig 1, Fig 2, Fig 3, Fig 4, Table 1
"""
import json, copy

NB = "benchmark.ipynb"

with open(NB, "r", encoding="utf-8") as f:
    nb = json.load(f)

cells = nb["cells"]
id2idx = {c.get("id", ""): i for i, c in enumerate(cells)}

# ─────────────────────────────────────────────────────────────────────────────
# 1. Patch cell-params: add RANDOM_SEED
# ─────────────────────────────────────────────────────────────────────────────
p_cell = cells[id2idx["cell-params"]]
old_src = "".join(p_cell["source"])
if "RANDOM_SEED" not in old_src:
    p_cell["source"] = [old_src + "\n\n# ── Reproducibility ──\nRANDOM_SEED = 42\nnp.random.seed(RANDOM_SEED)\nprint(f'Random seed fixed: {RANDOM_SEED}')\n"]
    print("Patched cell-params: added RANDOM_SEED")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Patch cell-benchmark: seed at top
# ─────────────────────────────────────────────────────────────────────────────
b_cell = cells[id2idx["cell-benchmark"]]
old_bsrc = "".join(b_cell["source"])
if "np.random.seed(RANDOM_SEED)" not in old_bsrc:
    b_cell["source"] = ["np.random.seed(RANDOM_SEED)  # reproducible trials\n\n" + old_bsrc]
    print("Patched cell-benchmark: seed at top")

# ─────────────────────────────────────────────────────────────────────────────
# 3. New cells to append after cell-summary-table
# ─────────────────────────────────────────────────────────────────────────────

def code_cell(cell_id, source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": [source],
    }

def md_cell(cell_id, source):
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": [source],
    }

# ── Section 6 header ─────────────────────────────────────────────────────────
SEC6 = md_cell("cell-sec6", """\
---
## Section 6 — Paper Figures

Publication-ready figures generated from `all_results` / `df`.
*(Run Section 4 first to populate `all_results`.)*

| Cell | Figure | What it shows |
|------|--------|---------------|
| Fig 1 | Scene screenshots | 5 environment renders (PyBullet TinyRenderer) |
| Fig 2 | Success-rate ablation | F1 & F3 on deep_hole + u_trap |
| Fig 3 | Kinematic quality | F5 jerk in zigzag · F2 clearance in reach_window |
| Fig 4 | EE trajectory comparison | Re-runs 4 trials for visual path comparison |
| Table 1 | Highlight table | One key metric per flag × environment |
""")

# ── Fig 1 ─────────────────────────────────────────────────────────────────────
FIG1 = code_cell("cell-fig1", """\
# ─────────────────────────────────────────────────────────────────────────────
# Fig 1: Simulation Environments & Challenges  (1 × 5 PyBullet scene renders)
# Uses p.getCameraImage() with TinyRenderer — no GUI window needed.
# ─────────────────────────────────────────────────────────────────────────────
import matplotlib.patches as mpatches
import numpy as np, matplotlib.pyplot as plt, pybullet as p

_W, _H = 480, 360
_VIEW = p.computeViewMatrix(
    cameraEyePosition   = [1.4, -1.1, 1.2],
    cameraTargetPosition= [0.25, 0.0, 0.35],
    cameraUpVector      = [0, 0, 1])
_PROJ = p.computeProjectionMatrixFOV(
    fov=50, aspect=_W/_H, nearVal=0.1, farVal=10.0)

def _proj2d(xyz, view, proj, w, h):
    V = np.array(view).reshape(4,4).T
    P = np.array(proj).reshape(4,4).T
    wp = np.array([*xyz, 1.0])
    clip = P @ V @ wp
    if abs(clip[3]) < 1e-9: return None
    n = clip[:3] / clip[3]
    return (n[0]+1)*0.5*w, (1-(n[1]+1)*0.5)*h

_ENV_ORDER = ['deep_hole','reach_window','u_trap','dense_forest','zigzag']
_ENV_TITLE = {
    'deep_hole'   : 'Deep Hole\\n(Kinematic singularity)',
    'reach_window': 'Reach Window\\n(Elbow clearance)',
    'u_trap'      : 'U-Trap\\n(Local minimum)',
    'dense_forest': 'Dense Forest\\n(Narrow passages)',
    'zigzag'      : 'Zigzag\\n(Jerk challenge)',
}

fig1, axes1 = plt.subplots(1, 5, figsize=(20, 4))
for ax, ek in zip(axes1, _ENV_ORDER):
    ed = ENVIRONMENTS[ek]
    oids = create_obstacles(ed)
    reset_robot(ROBOT_ID, JOINT_IDX)
    _, _, rgba, _, _ = p.getCameraImage(
        width=_W, height=_H,
        viewMatrix=_VIEW, projectionMatrix=_PROJ,
        renderer=p.ER_TINY_RENDERER)
    img = np.array(rgba, dtype=np.uint8).reshape(_H, _W, 4)[:, :, :3]
    remove_obstacles(oids)

    ax.imshow(img)
    ax.set_title(_ENV_TITLE[ek], fontsize=9, fontweight='bold', pad=5)
    ax.axis('off')

    sp = _proj2d(ed['start_pos'], _VIEW, _PROJ, _W, _H)
    gp = _proj2d(ed['goal_pos'],  _VIEW, _PROJ, _W, _H)
    for pt, col, lbl in [(sp,'#00e676','S'), (gp,'#ff9100','G')]:
        if pt and 0 < pt[0] < _W and 0 < pt[1] < _H:
            ax.plot(*pt, '*', color=col, ms=16, mec='white', mew=0.8, zorder=5)
            ax.text(pt[0]+10, pt[1]-10, lbl, color=col,
                    fontsize=9, fontweight='bold', zorder=6)

_leg = [mpatches.Patch(color='#00e676', label='Start (S)'),
        mpatches.Patch(color='#ff9100', label='Goal (G)')]
fig1.legend(handles=_leg, loc='lower center', ncol=2, fontsize=10,
            bbox_to_anchor=(0.5,-0.04), frameon=True)
plt.suptitle('Fig. 1 — Simulation Environments & Challenges',
             fontsize=13, fontweight='bold', y=1.04)
plt.tight_layout()
plt.savefig('fig1_environments.png', dpi=150, bbox_inches='tight')
plt.show()
print('Fig 1 saved → fig1_environments.png')
""")

# ── Fig 2 ─────────────────────────────────────────────────────────────────────
FIG2 = code_cell("cell-fig2", """\
# ─────────────────────────────────────────────────────────────────────────────
# Fig 2: Ablation — Success Rate on hardest envs  (F1 & F3 vs Original)
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np, matplotlib.pyplot as plt

_F2_ENVS    = ['deep_hole', 'u_trap']
_F2_CFGS    = ['Original_RRT*', 'Enh_F1_TaskManip', 'Enh_F3_Adaptive']
_F2_LABELS  = ['Original RRT*',  'F1  Task-Manip',  'F3  Adaptive Weight']
_F2_COLORS  = ['#888888',        '#7BAFD4',          '#1A5276']
_ENV_NAMES  = {'deep_hole': 'Deep Hole', 'u_trap': 'U-Trap'}

def _sr(cfg, env):
    r = df[(df.config==cfg) & (df.env==env)]
    return float(r['success_rate'].values[0]) if len(r) else 0.0

x   = np.arange(len(_F2_ENVS))
bw  = 0.22
fig2, ax2 = plt.subplots(figsize=(6.5, 5))

for i, (lbl, col) in enumerate(zip(_F2_LABELS, _F2_COLORS)):
    vals = [_sr(cfg, env) for env, cfg in [(e, _F2_CFGS[i]) for e in _F2_ENVS]]
    bars = ax2.bar(x + (i-1)*bw, vals, width=bw*0.88,
                   label=lbl, color=col, edgecolor='white', linewidth=0.6)
    for bar, v in zip(bars, vals):
        if v > 0:
            ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.2,
                     f'{v:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax2.set_xticks(x)
ax2.set_xticklabels([_ENV_NAMES[e] for e in _F2_ENVS], fontsize=12)
ax2.set_ylabel('Success Rate (%)', fontsize=11)
ax2.set_ylim(0, 115)
ax2.legend(fontsize=10, framealpha=0.9)
ax2.grid(axis='y', alpha=0.3, linestyle='--')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.set_title(
    'Fig. 2 — Ablation: Success Rate (F1 & F3)\\n'
    'F3 Adaptive Weight dramatically improves local-minimum escape',
    fontsize=10, fontweight='bold', pad=10)
plt.tight_layout()
plt.savefig('fig2_success_ablation.png', dpi=150, bbox_inches='tight')
plt.show()
print('Fig 2 saved → fig2_success_ablation.png')
""")

# ── Fig 3 ─────────────────────────────────────────────────────────────────────
FIG3 = code_cell("cell-fig3", """\
# ─────────────────────────────────────────────────────────────────────────────
# Fig 3: Kinematic Quality & Safety
#   (a) Zigzag — Avg Jerk:       Original vs F5 Jerk-Smooth
#   (b) Reach Window — Elbow Clr: Original vs F2 Whole-Body APF
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np, matplotlib.pyplot as plt

def _val(cfg, env, col):
    r = df[(df.config==cfg) & (df.env==env)]
    return float(r[col].values[0]) if len(r) else 0.0

fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10, 5))

# ── (a) Avg Jerk in Zigzag ────────────────────────────────────────────────
_J_CFGS = ['Original_RRT*', 'Enh_F5_Jerk']
_J_LBLS = ['Original RRT*', 'F5  Jerk-Smooth']
_J_COLS = ['#888888', '#27AE60']
jvals   = [_val(c, 'zigzag', 'avg_jerk') for c in _J_CFGS]
bars3a  = ax3a.bar(_J_LBLS, jvals, color=_J_COLS, edgecolor='white', width=0.45)
for bar, v in zip(bars3a, jvals):
    ax3a.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(jvals)*0.015,
              f'{v:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
if jvals[0] > 1e-9:
    drop = (jvals[0]-jvals[1])/jvals[0]*100
    ax3a.text(0.97, 0.96, f'\\u2193 {drop:.1f}%',
              transform=ax3a.transAxes, ha='right', va='top',
              fontsize=14, fontweight='bold', color='#27AE60',
              bbox=dict(boxstyle='round,pad=0.3', fc='#eafaf1', ec='#27AE60', alpha=0.9))
ax3a.set_ylabel('Average Jerk  (3rd-diff norm)', fontsize=10)
ax3a.set_title('(a)  Zigzag — Average Jerk\\n[F5: Jerk-Continuous Smoothing]',
               fontsize=10, fontweight='bold')
ax3a.set_ylim(0, max(jvals)*1.28)
ax3a.grid(axis='y', alpha=0.3, linestyle='--')
ax3a.spines['top'].set_visible(False); ax3a.spines['right'].set_visible(False)

# ── (b) Elbow Clearance in Reach Window ──────────────────────────────────
_C_CFGS = ['Original_RRT*', 'Enh_F2_WholeBody']
_C_LBLS = ['Original RRT*', 'F2  Whole-Body APF']
_C_COLS = ['#888888', '#2E86C1']
cvals   = [_val(c, 'reach_window', 'mid_link_clr_m') for c in _C_CFGS]
bars3b  = ax3b.bar(_C_LBLS, cvals, color=_C_COLS, edgecolor='white', width=0.45)
for bar, v in zip(bars3b, cvals):
    ax3b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(cvals)*0.015,
              f'{v:.3f} m', ha='center', va='bottom', fontsize=11, fontweight='bold')
if cvals[0] > 1e-9 and cvals[1] > cvals[0]:
    gain = (cvals[1]-cvals[0])/cvals[0]*100
    ax3b.text(0.97, 0.96, f'\\u2191 {gain:.1f}%',
              transform=ax3b.transAxes, ha='right', va='top',
              fontsize=14, fontweight='bold', color='#2E86C1',
              bbox=dict(boxstyle='round,pad=0.3', fc='#eaf4fb', ec='#2E86C1', alpha=0.9))
ax3b.set_ylabel('Min Elbow Clearance  (m)', fontsize=10)
ax3b.set_title('(b)  Reach Window — Elbow Clearance\\n[F2: Whole-Body APF]',
               fontsize=10, fontweight='bold')
ax3b.set_ylim(0, max(cvals)*1.3 if max(cvals)>0 else 1)
ax3b.grid(axis='y', alpha=0.3, linestyle='--')
ax3b.spines['top'].set_visible(False); ax3b.spines['right'].set_visible(False)

plt.suptitle('Fig. 3 — Kinematic Quality & Safety: F5 Jerk · F2 Clearance',
             fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig3_kinematic_quality.png', dpi=150, bbox_inches='tight')
plt.show()
print('Fig 3 saved → fig3_kinematic_quality.png')
""")

# ── Fig 4 ─────────────────────────────────────────────────────────────────────
FIG4 = code_cell("cell-fig4", """\
# ─────────────────────────────────────────────────────────────────────────────
# Fig 4: Qualitative EE Trajectory Comparison
#   Row 1: zigzag  — Original vs F5 Jerk-Smooth   (top-down x-y)
#   Row 2: u_trap  — Original vs F3 Adaptive       (side-view  x-z)
# ⚠️  Re-runs 4 single trials (~3-6 min).  Skip cell if not needed.
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np, matplotlib.pyplot as plt, pybullet as p, traceback

def _run1(env_key, cfg_name, seed=42):
    np.random.seed(seed)
    ed   = ENVIRONMENTS[env_key]
    cdef = next((c for c in CONFIGS if c['name']==cfg_name), None)
    if cdef is None: return None
    oids = create_obstacles(ed)
    reset_robot(ROBOT_ID, JOINT_IDX)
    lkw  = {**PLANNER_KWARGS, **ed.get('planner_kwargs', {})}
    td   = ed.get('task_direction', None)
    sm   = None
    try:
        if cdef['planner'] == 'original':
            pl   = RRTStarAPF(robot_id=ROBOT_ID, end_effector_link=EE_LINK,
                              joint_indices=JOINT_IDX, **lkw)
            path = pl.plan(ed['start_pos'], ed['goal_pos'])
            sm   = pl.smooth_path(path) if path else None
        else:
            pl   = RRTStarAPFEnhanced(robot_id=ROBOT_ID, end_effector_link=EE_LINK,
                                      joint_indices=JOINT_IDX,
                                      **lkw, **cdef.get('flags', {}))
            kw   = {'task_direction': td} if td else {}
            path = pl.plan(ed['start_pos'], ed['goal_pos'], **kw)
            sm   = pl.smooth_path(path) if path else None
    except Exception:
        traceback.print_exc()
    remove_obstacles(oids)
    return sm

def _ee_pts(path, steps=4):
    if path is None: return None
    pts = []
    for i in range(len(path)):
        c = np.array(path[i])
        if i < len(path)-1:
            nc = np.array(path[i+1])
            for k in range(steps):
                _set_joints(ROBOT_ID, JOINT_IDX, c + k/steps*(nc-c))
                pts.append(np.array(p.getLinkState(ROBOT_ID, EE_LINK)[0]))
        else:
            _set_joints(ROBOT_ID, JOINT_IDX, c)
            pts.append(np.array(p.getLinkState(ROBOT_ID, EE_LINK)[0]))
    return np.array(pts) if pts else None

_ROWS = [
    ('zigzag', 'Original_RRT*', 'Enh_F5_Jerk',
     0, 1, 'x (m)', 'y (m)',
     'Zigzag — top-down view',
     '(a) Original RRT*', '(b) F5 Jerk-Smooth'),
    ('u_trap', 'Original_RRT*', 'Enh_F3_Adaptive',
     0, 2, 'x (m)', 'z (m)',
     'U-Trap — side view',
     '(c) Original RRT*', '(d) F3 Adaptive Weight'),
]
_CO = '#CC3333'; _CE = '#2255CC'

fig4, axes4 = plt.subplots(2, 2, figsize=(12, 8))
for row, (env, co_cfg, ce_cfg, ai, aj, xl, yl, rowlbl, to, te) in enumerate(_ROWS):
    print(f'[Fig4] {env}: {co_cfg}...')
    path_o = _run1(env, co_cfg)
    print(f'[Fig4] {env}: {ce_cfg}...')
    path_e = _run1(env, ce_cfg)
    traj_o = _ee_pts(path_o)
    traj_e = _ee_pts(path_e)

    for col, (traj, color, ttl) in enumerate(
            [(traj_o, _CO, to), (traj_e, _CE, te)]):
        ax = axes4[row][col]
        ax.set_title(ttl, fontsize=11, fontweight='bold')
        ax.set_xlabel(xl, fontsize=9); ax.set_ylabel(yl, fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        if traj is not None and len(traj) >= 2:
            ax.plot(traj[:,ai], traj[:,aj], '-', color=color, lw=2.2, zorder=3)
            ax.plot(traj[0,ai],  traj[0,aj],  '*', color='#00e676', ms=14, zorder=5,
                    mec='black', mew=0.5, label='Start')
            ax.plot(traj[-1,ai], traj[-1,aj], '*', color='#ff9100', ms=14, zorder=5,
                    mec='black', mew=0.5, label='Goal')
            ax.legend(fontsize=8, loc='best')
            # Mark sharp turns on original path
            if col == 0 and row == 0 and len(traj) > 6:
                dv = np.diff(traj[:,[ai,aj]], axis=0)
                nm = np.linalg.norm(dv, axis=1, keepdims=True) + 1e-9
                d  = dv / nm
                cos_t = np.clip(np.sum(d[:-1]*d[1:], axis=1), -1, 1)
                for si in np.argsort(cos_t)[:3]:
                    ax.annotate('\\u26a0', xy=(traj[si+1,ai], traj[si+1,aj]),
                                fontsize=14, color='red', ha='center', zorder=6)
        else:
            ax.text(0.5, 0.5, 'No path found', ha='center', va='center',
                    transform=ax.transAxes, color='red', fontsize=12)
    # Row annotation
    fig4.text(0.01, 0.74-row*0.47, rowlbl,
              fontsize=9, style='italic', va='center', rotation=90, color='#555')

plt.suptitle('Fig. 4 — Qualitative EE Trajectory Comparison',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('fig4_trajectory_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print('Fig 4 saved → fig4_trajectory_comparison.png')
""")

# ── Table 1 ───────────────────────────────────────────────────────────────────
TAB1 = code_cell("cell-tab1", """\
# ─────────────────────────────────────────────────────────────────────────────
# Table 1: Academic Three-Line Highlight Table
# One key metric per (flag × environment)
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np, matplotlib.pyplot as plt, matplotlib.lines as mlines

_T1_CFGS = [
    ('Original_RRT*',    'Original RRT*'),
    ('Enh_F1_TaskManip', 'F1  Task-Manip'),
    ('Enh_F2_WholeBody', 'F2  Whole-Body APF'),
    ('Enh_F3_Adaptive',  'F3  Adaptive Weight'),
    ('Enh_F4_Informed',  'F4  Informed RRT*'),
    ('Enh_F5_Jerk',      'F5  Jerk-Smooth'),
]

# (header, env, df_col, fmt_str, higher_is_better)
_T1_COLS = [
    ('U-Trap\\nSuccess (%)',       'u_trap',       'success_rate',   '{:.1f}', True),
    ('Deep Hole\\nSuccess (%)',    'deep_hole',     'success_rate',   '{:.1f}', True),
    ('Zigzag\\nAvg Jerk',         'zigzag',        'avg_jerk',       '{:.4f}', False),
    ('ReachWin\\nElbow Clr (m)',   'reach_window',  'mid_link_clr_m', '{:.3f}', True),
    ('DenseForest\\nEE Len (m)',   'dense_forest',  'ee_length_m',    '{:.3f}', False),
]

def _v(cfg, env, col):
    r = df[(df.config==cfg) & (df.env==env)]
    if not len(r): return None
    v = float(r[col].values[0])
    return v if v > 0 else None

# Find per-column best
_best = []
for _, env, col, _, hb in _T1_COLS:
    vals = [_v(k, env, col) for k, _ in _T1_CFGS]
    numeric = [v for v in vals if v is not None]
    _best.append((max(numeric) if hb else min(numeric)) if numeric else None)

# Build cell text + bold mask
_tdata, _bold = [], []
for cfg_k, cfg_l in _T1_CFGS:
    row_t, row_b = [cfg_l], [True]
    for ci, (_, env, col, fmt, hb) in enumerate(_T1_COLS):
        v = _v(cfg_k, env, col)
        if v is None:
            row_t.append('—'); row_b.append(False)
        else:
            row_t.append(fmt.format(v))
            row_b.append(_best[ci] is not None and abs(v - _best[ci]) < 1e-9)
    _tdata.append(row_t)
    _bold.append(row_b)

_col_labels = ['Config'] + [c[0] for c in _T1_COLS]
_ncols      = len(_col_labels)
_nrows      = len(_tdata)

fig5, ax5 = plt.subplots(figsize=(14, 3.6))
ax5.axis('off')

tbl = ax5.table(
    cellText=_tdata, colLabels=_col_labels,
    cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)

# Clear all default borders, then style
for (r, c), cell in tbl.get_celld().items():
    cell.set_linewidth(0)
    cell.set_edgecolor('none')
    if r == 0:                       # header row
        cell.set_text_props(fontweight='bold', fontsize=9.5)
        cell.set_facecolor('#EBF5FB')
    elif r % 2 == 0:
        cell.set_facecolor('#FDFEFE')
    else:
        cell.set_facecolor('#FFFFFF')

# Bold + blue highlight for best values
for r in range(1, _nrows+1):
    for c in range(_ncols):
        if _bold[r-1][c]:
            tbl[r, c].set_text_props(fontweight='bold', color='#1A5276')
            tbl[r, c].set_facecolor('#D6EAF8')

# Draw three academic horizontal rules via axes lines
fig5.canvas.draw()
renderer = fig5.canvas.get_renderer()

def _row_y(r, top=True):
    cell = tbl[r, 0]
    bb   = cell.get_window_extent(renderer)
    fbb  = fig5.get_window_extent(renderer)
    return (bb.y1 if top else bb.y0) / fbb.height

y_top = _row_y(0, top=True)   # top of header   → thick line
y_mid = _row_y(0, top=False)  # bottom of header → thin line
y_bot = _row_y(_nrows, top=False)  # bottom of last row → thick line

for y, lw in [(y_top, 1.8), (y_mid, 1.2), (y_bot, 1.8)]:
    fig5.add_artist(mlines.Line2D([0.02, 0.98], [y, y],
                                  transform=fig5.transFigure,
                                  color='black', lw=lw, zorder=10))

plt.suptitle(
    'Table 1 — Quantitative Highlights: Key Metric per Flag\\n'
    '(Bold blue = best in column;  "—" = not primary metric for this flag)',
    fontsize=11, fontweight='bold', y=1.08)
plt.tight_layout()
plt.savefig('table1_highlight.png', dpi=150, bbox_inches='tight')
plt.show()
print('Table 1 saved → table1_highlight.png')
""")

# ─────────────────────────────────────────────────────────────────────────────
# Splice new cells after cell-summary-table
# ─────────────────────────────────────────────────────────────────────────────
insert_after = id2idx["cell-summary-table"]

# Remove stale cells if re-running patch
new_ids = {"cell-sec6","cell-fig1","cell-fig2","cell-fig3","cell-fig4","cell-tab1"}
cells = [c for c in cells if c.get("id","") not in new_ids]
nb["cells"] = cells

# Recompute index after removal
id2idx = {c.get("id", ""): i for i, c in enumerate(cells)}
insert_after = id2idx["cell-summary-table"]

new_cells = [SEC6, FIG1, FIG2, FIG3, FIG4, TAB1]
for i, nc in enumerate(new_cells):
    cells.insert(insert_after + 1 + i, nc)

nb["cells"] = cells

with open(NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"\nDone. Notebook now has {len(nb['cells'])} cells.")
print("New cells appended: cell-sec6, cell-fig1..fig4, cell-tab1")
