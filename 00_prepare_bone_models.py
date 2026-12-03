# =============================================================================
# 00_prepare_bone_models.py
# One-time helper: converts OpenSim Gait2392 bone meshes (.vtp) into STL files
# that both the R and Python tabs of 03-interactive-plots.qmd can read.
#
# Source geometry: opensim-org/opensim-models (Geometry/ folder), Gait2392 model
#   Delp et al. (1990); Thelen, Seth, Anderson & Delp. License: CC BY 3.0
#   https://github.com/opensim-org/opensim-models
#
# What this script does:
#   1. Reads femur_r.vtp, tibia_r.vtp, fibula.vtp
#   2. Places the tibia + fibula under the femur at full knee extension
#      (knee joint center from the Gait2392 knee_r joint at 0 degrees)
#   3. Re-orients from OpenSim axes (X anterior, Y up, Z right) to
#      plotting axes (x = lateral, y = anterior, z = up) and converts m -> cm
#   4. Writes femur_r.stl, tibia_r.stl, fibula_r.stl to ./data/bones/
#
# Requires: pip install pyvista
# =============================================================================

import os
import numpy as np
import pyvista as pv

src_dir = "./data/bones/opensim_vtp"   # put the downloaded .vtp files here
out_dir = "./data/bones"
os.makedirs(out_dir, exist_ok=True)

# Knee joint center (tibia origin) expressed in the femur frame, knee angle = 0.
# From the SimmSpline translation functions of knee_r in gait2392 at 0 rad.
knee_offset = np.array([-0.0052, -0.3953, 0.0])

files = {
    "femur_r":  ("femur_r.vtp", np.zeros(3)),   # femur origin = hip joint center
    "tibia_r":  ("tibia_r.vtp", knee_offset),
    "fibula_r": ("fibula.vtp",  knee_offset),   # fibula belongs to the tibia body
}

for name, (fname, offset) in files.items():
    mesh = pv.read(os.path.join(src_dir, fname)).triangulate()
    xyz = np.asarray(mesh.points) + offset                 # move into femur frame
    xyz = xyz[:, [2, 0, 1]] * 100                          # (Z, X, Y) -> (x, y, z), m -> cm
    mesh.points = xyz
    mesh.save(os.path.join(out_dir, name + ".stl"), binary=True)   # binary STL (the usual format)
    print(f"{name}: {mesh.n_points} vertices, {mesh.n_cells} triangles")
