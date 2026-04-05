"""
patch_minmanip.py
Changes avg_manipulability → min_manipulability (minimum directional manip
along the path) across all relevant notebook cells.
"""
import json, re

NB = "benchmark.ipynb"
with open(NB, "r", encoding="utf-8") as f:
    nb = json.load(f)

cells  = nb["cells"]
id2idx = {c.get("id", ""): i for i, c in enumerate(cells)}

def src(cid):   return "".join(cells[id2idx[cid]]["source"])
def wsrc(cid, s): cells[id2idx[cid]]["source"] = [s]

# ─────────────────────────────────────────────────────────────────────────────
# 1. cell-helpers: add compute_min_directional_manip after the avg version
# ─────────────────────────────────────────────────────────────────────────────
h = src("cell-helpers")

MIN_FUNC = '''
def compute_min_directional_manip(robot_id, ee_link, joint_indices, path):
    """Minimum directional manipulability along the path.

    Same per-waypoint computation as the average version, but returns the
    *minimum* value.  This is the key safety metric: it penalises paths that
    pass through even a single near-singular configuration.
    Higher min = arm never enters a low-dexterity pose along the whole path.
    """
    if not path or len(path) < 2:
        return 0.0
    nj = len(joint_indices)
    zeros = [0.0] * nj

    ee_pos = []
    for cfg in path:
        _set_joints(robot_id, joint_indices, cfg)
        ee_pos.append(np.array(p.getLinkState(robot_id, ee_link)[0]))

    values = []
    for i, cfg in enumerate(path):
        if i == 0:
            tangent = ee_pos[1] - ee_pos[0]
        elif i == len(path) - 1:
            tangent = ee_pos[-1] - ee_pos[-2]
        else:
            tangent = ee_pos[i+1] - ee_pos[i-1]

        t_norm = float(np.linalg.norm(tangent))
        if t_norm < 1e-9:
            continue
        u_d = tangent / t_norm

        q = [float(cfg[j]) for j in range(nj)]
        _set_joints(robot_id, joint_indices, cfg)
        try:
            jt, _ = p.calculateJacobian(robot_id, ee_link, [0, 0, 0], q, zeros, zeros)
            J = np.array(jt)[:3, np.array(joint_indices)]
            JJT = J @ J.T
            JJT_inv = np.linalg.inv(JJT + 1e-10 * np.eye(3))
            denom = float(u_d @ JJT_inv @ u_d)
            if denom > 1e-12:
                values.append(1.0 / math.sqrt(denom))
        except Exception:
            pass

    return float(np.min(values)) if values else 0.0

'''

# Insert the new function right after compute_avg_directional_manip block
# (before compute_smoothness)
h2 = h.replace(
    "def compute_smoothness(path):",
    MIN_FUNC + "def compute_smoothness(path):"
)
wsrc("cell-helpers", h2)
print("cell-helpers: added compute_min_directional_manip")

# ─────────────────────────────────────────────────────────────────────────────
# 2. cell-pybullet-utils: aggregate — add min_manipulability to key list
# ─────────────────────────────────────────────────────────────────────────────
pu = src("cell-pybullet-utils")
pu2 = pu.replace(
    "for key in ['planning_time','sampling_count','ee_length','avg_manipulability',",
    "for key in ['planning_time','sampling_count','ee_length','avg_manipulability','min_manipulability',"
)
wsrc("cell-pybullet-utils", pu2)
print("cell-pybullet-utils: added min_manipulability to aggregate keys")

# ─────────────────────────────────────────────────────────────────────────────
# 3. cell-run-trial: initialise + compute min_manipulability
# ─────────────────────────────────────────────────────────────────────────────
rt = src("cell-run-trial")

# Add min_manipulability to base dict initialisation
rt2 = rt.replace(
    "ee_length=0.0, avg_manipulability=0.0,",
    "ee_length=0.0, avg_manipulability=0.0, min_manipulability=0.0,"
)

# Add computation after the avg line
rt2 = rt2.replace(
    "base['avg_manipulability'] = compute_avg_directional_manip(\n            robot_id, ee_link, joint_indices, smoothed)",
    "base['avg_manipulability'] = compute_avg_directional_manip(\n            robot_id, ee_link, joint_indices, smoothed)\n\n        # Min directional manipulability — worst-case dexterity on path\n        base['min_manipulability'] = compute_min_directional_manip(\n            robot_id, ee_link, joint_indices, smoothed)"
)

# Update print line
rt2 = rt2.replace(
    "f' dir_manip={base[\"avg_manipulability\"]:.4f}'",
    "f' avg_dmanip={base[\"avg_manipulability\"]:.4f} min_dmanip={base[\"min_manipulability\"]:.4f}'"
)
wsrc("cell-run-trial", rt2)
print("cell-run-trial: added min_manipulability computation")

# ─────────────────────────────────────────────────────────────────────────────
# 4. cell-table: add min_manip column to dataframe
# ─────────────────────────────────────────────────────────────────────────────
tb = src("cell-table")
tb2 = tb.replace(
    "'avg_manip':       round(agg.get('avg_manipulability_mean',0), 5),",
    "'avg_manip':       round(agg.get('avg_manipulability_mean',0), 5),\n                'min_manip':       round(agg.get('min_manipulability_mean',0), 5),"
)
wsrc("cell-table", tb2)
print("cell-table: added min_manip column")

# ─────────────────────────────────────────────────────────────────────────────
# 5. cell-plot-all: replace avg_manip metric row with min_manip
# ─────────────────────────────────────────────────────────────────────────────
pa = src("cell-plot-all")
pa2 = pa.replace(
    "('avg_manip',       'Dir. Manipulability (path tangent)','higher is better'),",
    "('min_manip',       'Min Dir. Manipulability (worst pose)','higher is better'),"
)
pa2 = pa2.replace(
    "higher_better = {'avg_manip',",
    "higher_better = {'min_manip',"
)
wsrc("cell-plot-all", pa2)
print("cell-plot-all: avg_manip → min_manip")

# ─────────────────────────────────────────────────────────────────────────────
# 6. cell-flag-contribution: same swap
# ─────────────────────────────────────────────────────────────────────────────
fc = src("cell-flag-contribution")
fc2 = fc.replace(
    "('avg_manip',      'Dir. Manip',             None,           True),",
    "('min_manip',      'Min Dir. Manip',          None,           True),"
)
fc2 = fc2.replace(
    "higher_better_fc = {'avg_manip',",
    "higher_better_fc = {'min_manip',"
)
wsrc("cell-flag-contribution", fc2)
print("cell-flag-contribution: avg_manip → min_manip")

# ─────────────────────────────────────────────────────────────────────────────
# 7. cell-per-env (radar chart)
# ─────────────────────────────────────────────────────────────────────────────
pe = src("cell-per-env")
pe2 = pe.replace(
    "norm_metrics = ['time_s','ee_length_m','avg_manip','min_clearance_m','success_rate','max_jerk']",
    "norm_metrics = ['time_s','ee_length_m','min_manip','min_clearance_m','success_rate','max_jerk']"
)
pe2 = pe2.replace(
    "norm_labels  = ['Time','EE Len','DirManip','EE Clr','Suc Rate','MaxJerk']",
    "norm_labels  = ['Time','EE Len','MinDManip','EE Clr','Suc Rate','MaxJerk']"
)
pe2 = pe2.replace(
    "higher_better_radar = {'avg_manip',",
    "higher_better_radar = {'min_manip',"
)
wsrc("cell-per-env", pe2)
print("cell-per-env: avg_manip → min_manip")

# ─────────────────────────────────────────────────────────────────────────────
# 8. cell-summary-table
# ─────────────────────────────────────────────────────────────────────────────
st = src("cell-summary-table")
st2 = st.replace(
    "higher_better_sum = {'avg_manip',",
    "higher_better_sum = {'min_manip',"
)
st2 = st2.replace(
    "('avg_manip',       'Dir. Manipulability (path tangent)',True),",
    "('min_manip',       'Min Dir. Manipulability (worst pose)',True),"
)
wsrc("cell-summary-table", st2)
print("cell-summary-table: avg_manip → min_manip")

# ─────────────────────────────────────────────────────────────────────────────
# Save
# ─────────────────────────────────────────────────────────────────────────────
with open(NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("\nDone — benchmark.ipynb updated.")
