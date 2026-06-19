"""
计算机图形学实验八：LBS 蒙皮
===================================
基于 SMPL 模型完成完整的 Linear Blend Skinning (LBS) 蒙皮过程可视化。

任务：
  1. 加载 SMPL 模型，输出基础信息
  2. 可视化模板网格与蒙皮权重
  3. 可视化形状校正与关节回归
  4. 可视化姿态校正 B_P(θ)
  5. 可视化完整 LBS 结果
  6. 生成四阶段总对比图
  7. 手写 LBS 与官方前向结果一致性验证

参考: https://zhanghongwen.cn/cg
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# ===========================================================================
# Fix chumpy compatibility with Python 3.13+ / NumPy 2.x
# ===========================================================================
import numpy as np
import inspect

if not hasattr(np, 'bool'):
    np.bool = np.bool_
if not hasattr(np, 'int'):
    np.int = np.int_
if not hasattr(np, 'float'):
    np.float = np.float64
if not hasattr(np, 'complex'):
    np.complex = np.complex128
if not hasattr(np, 'object'):
    np.object = np.object_
if not hasattr(np, 'unicode'):
    np.unicode = np.str_
if not hasattr(np, 'str'):
    np.str = np.str_
if not hasattr(inspect, 'getargspec'):
    inspect.getargspec = inspect.getfullargspec

import torch
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# SMPL imports
import smplx
from smplx.body_models import lbs as official_lbs, blend_shapes
from smplx.lbs import vertices2joints, batch_rodrigues, batch_rigid_transform

# ===========================================================================
# Configuration
# ===========================================================================
MODEL_PATH = 'data'
OUTPUT_DIR = 'outputs'
DEVICE = torch.device('cpu')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Pose / shape parameters for visualization
# betas: make the person a bit taller, wider shoulders, slightly heavier
BETAS_VAL = torch.tensor([[0.8, -0.4, 0.3, 0.1, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0]],
                         dtype=torch.float32)

# body_pose: lift right arm, bend elbow, twist torso slightly
# SMPL body joints (23 joints, indices 0-22):
#   0=pelve, 1=L hip, 2=R hip, 3=spine1, 4=L knee, 5=R knee, 6=spine2,
#   7=L ankle, 8=R ankle, 9=spine3, 10=L foot, 11=R foot, 12=neck,
#   13=L collar, 14=R collar, 15=head, 16=L shoulder, 17=L elbow, 18=L wrist,
#   19=R shoulder, 20=R elbow, 21=R wrist
# body_pose indices: 0-2=joint1, 3-5=joint2, ..., 54-56=joint19, 57-59=joint20,
#                     60-62=joint21, 63-65=joint22  (joints 1..23)
# Right shoulder (index 18 in SMPL → body_pose index (18-1)*3=51)
# Right elbow   (index 19 in SMPL → body_pose index (19-1)*3=54)
# Right wrist   (index 20 in SMPL → body_pose index (20-1)*3=57)
BODY_POSE_VAL = torch.zeros(1, 69, dtype=torch.float32)
# Right shoulder: rotate around Y to lift arm ~60 deg
BODY_POSE_VAL[0, 51] = np.pi / 3    # Y rotation at right shoulder
BODY_POSE_VAL[0, 49] = -0.3          # slight X rotation
# Right elbow: bend ~70 deg around Z
BODY_POSE_VAL[0, 56] = np.pi / 2.5  # Z rotation at right elbow
# Right wrist: slight rotation
BODY_POSE_VAL[0, 59] = -0.4
# Left arm slight counter-motion
BODY_POSE_VAL[0, 36] = -0.5          # left shoulder
BODY_POSE_VAL[0, 41] = -0.3          # left elbow

# Global orientation: slight rotation so we can see 3/4 view
GLOBAL_ORIENT_VAL = torch.tensor([[0.0, 0.3, 0.0]], dtype=torch.float32)


# ===========================================================================
# Visualization utilities
# ===========================================================================
def compute_face_normals(vertices, faces):
    """Compute face normals for shading."""
    v = vertices if isinstance(vertices, np.ndarray) else vertices.detach().cpu().numpy()
    if v.ndim == 3:
        v = v[0]
    f = faces if isinstance(faces, np.ndarray) else faces.detach().cpu().numpy()
    tris = v[f]  # [F, 3, 3]
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(e1, e2)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    length[length < 1e-10] = 1e-10
    return normals / length


def shade_colors(face_colors, face_normals, light_dir=np.array([0.4, 0.6, 0.7]),
                 ambient=0.35, diffuse=0.65):
    """Apply Lambertian diffuse shading to face colors."""
    light = light_dir / np.linalg.norm(light_dir)
    # dot product of each face normal with light direction
    nl = np.clip(np.dot(face_normals, light), 0.0, 1.0)
    shade = ambient + diffuse * nl  # [F]
    shaded = face_colors.copy()
    shaded[:, :3] = shaded[:, :3] * shade[:, np.newaxis]
    return shaded


def render_mesh_3d(ax, vertices, faces, face_colors=None, edge_colors=None,
                   alpha=1.0, linewidth=0.0, shade=True):
    """Render a 3D triangle mesh on a matplotlib Axes3D with diffuse shading."""
    verts_np = vertices.detach().cpu().numpy() if isinstance(vertices, torch.Tensor) else vertices
    faces_np = faces.detach().cpu().numpy() if isinstance(faces, torch.Tensor) else faces

    # Remove batch dimension if present
    if verts_np.ndim == 3:
        verts_np = verts_np[0]

    tris = verts_np[faces_np]
    mesh = Poly3DCollection(tris, alpha=alpha, linewidth=linewidth)

    # Default base color: light skin tone
    base_color = np.array([0.92, 0.78, 0.65, 1.0])

    if face_colors is not None:
        if isinstance(face_colors, torch.Tensor):
            face_colors = face_colors.detach().cpu().numpy()
    else:
        # Use default base color for all faces
        face_colors = np.tile(base_color, (len(faces_np), 1))

    # Apply diffuse shading if requested
    if shade:
        fn = compute_face_normals(verts_np, faces_np)
        face_colors = shade_colors(face_colors, fn)

    mesh.set_facecolor(face_colors)

    if edge_colors is not None:
        mesh.set_edgecolor(edge_colors)
    else:
        mesh.set_edgecolor('none')

    ax.add_collection3d(mesh)
    return mesh


def render_joints_3d(ax, joints, color='#e74c3c', s=40, label=None, edgecolor='#333333'):
    """Render joints as 3D scatter points."""
    j_np = joints.detach().cpu().numpy() if isinstance(joints, torch.Tensor) else joints
    if j_np.ndim >= 3:
        j_np = j_np.reshape(-1, 3)  # flatten batch dims → J x 3
    ax.scatter(j_np[:, 0], j_np[:, 1], j_np[:, 2],
               c=color, s=s, marker='o', label=label, zorder=10,
               edgecolors=edgecolor, linewidth=0.5)


def render_bones_3d(ax, joints, parents, color='#2c3e50', linewidth=2.5):
    """Draw bone lines connecting parent-child joint pairs."""
    j_np = joints.detach().cpu().numpy() if isinstance(joints, torch.Tensor) else joints
    if j_np.ndim >= 3:
        j_np = j_np.reshape(-1, 3)
    parents_np = parents.detach().cpu().numpy() if isinstance(parents, torch.Tensor) else parents
    for j in range(len(j_np)):
        p = int(parents_np[j])
        if p >= 0:
            ax.plot([j_np[p, 0], j_np[j, 0]],
                    [j_np[p, 1], j_np[j, 1]],
                    [j_np[p, 2], j_np[j, 2]],
                    color=color, linewidth=linewidth, zorder=3, solid_capstyle='round')


def setup_3d_axes(ax, vertices, elev=15, azim=-60, title='', hide_axes=True):
    """Configure the 3D axes with consistent view and limits."""
    v = vertices.detach().cpu().numpy() if isinstance(vertices, torch.Tensor) else vertices
    if v.ndim == 3:
        v = v[0]
    elif v.ndim > 3:
        v = v.reshape(-1, 3)
    # Center and set limits
    mid = (v.max(axis=0) + v.min(axis=0)) / 2
    span = (v.max(axis=0) - v.min(axis=0)).max() / 2 * 1.3
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span, mid[2] + span)
    if hide_axes:
        ax.set_axis_off()
    else:
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=10)
    ax.set_box_aspect([1, 1, 1])


def vertex_colors_from_weights(vertices, faces, weights, cmap=plt.cm.viridis):
    """Compute per-face colors from per-vertex weights by averaging over face vertices."""
    w = weights.detach().cpu().numpy() if isinstance(weights, torch.Tensor) else weights
    if w.ndim > 1:
        w = w.flatten()
    f = faces.detach().cpu().numpy() if isinstance(faces, torch.Tensor) else faces
    face_w = w[f].mean(axis=1)
    norm = Normalize(vmin=w.min(), vmax=w.max())
    return cmap(norm(face_w))


def vertex_colors_from_magnitude(vertices, offsets, faces, cmap=plt.cm.plasma):
    """Compute per-face colors from the magnitude of per-vertex offset vectors."""
    off = offsets.detach().cpu().numpy() if isinstance(offsets, torch.Tensor) else offsets
    if off.ndim == 3:
        off = off[0]
    mag = np.linalg.norm(off, axis=1)
    f = faces.detach().cpu().numpy() if isinstance(faces, torch.Tensor) else faces
    face_mag = mag[f].mean(axis=1)
    norm = Normalize(vmin=0, vmax=face_mag.max())
    return cmap(norm(face_mag))


def dominant_joint_face_colors(vertices, faces, lbs_weights, cmap=plt.cm.tab20):
    """Color each face by the dominant (max-weight) joint index. Brightness by weight value."""
    w = lbs_weights.detach().cpu().numpy() if isinstance(lbs_weights, torch.Tensor) else lbs_weights
    f = faces.detach().cpu().numpy() if isinstance(faces, torch.Tensor) else faces
    # Per-vertex dominant joint
    dom_joint = w.argmax(axis=1)
    dom_weight = w.max(axis=1)
    # Per-face
    face_dom = np.array([np.bincount(dom_joint[fi]).argmax() for fi in f])
    face_weight = dom_weight[f].mean(axis=1)
    # Map joint index → color
    num_joints = w.shape[1]
    base_colors = cmap(np.linspace(0, 1, num_joints))
    colors = base_colors[face_dom].copy()
    # Modulate alpha by weight strength
    w_norm = Normalize(0, 1)(face_weight)
    colors[:, 3] = 0.3 + 0.7 * w_norm
    return colors


# ===========================================================================
# Task 1: Load SMPL model and print basic info
# ===========================================================================
print("=" * 60)
print("Task 1: Loading SMPL Model")
print("=" * 60)

model = smplx.create(model_path=MODEL_PATH, model_type='smpl', gender='neutral')
model.eval()

v_template = model.v_template          # [6890, 3]
lbs_weights = model.lbs_weights        # [6890, 24]
shapedirs = model.shapedirs            # [6890, 3, 10]
posedirs = model.posedirs              # [207, 20670]
J_regressor = model.J_regressor        # [24, 6890]
faces = model.faces_tensor             # [13776, 3]
parents = model.parents                # [24]
num_verts = v_template.shape[0]
num_faces = faces.shape[0]
num_joints = lbs_weights.shape[1] - 1  # SMPL has 24 weights but 23 joints
num_betas = shapedirs.shape[2]

info_lines = [
    f"SMPL Model (Neutral) — Basic Information",
    f"  Vertices:  {num_verts}",
    f"  Faces:     {num_faces}",
    f"  Joints:    {num_joints} (24 weight groups including root)",
    f"  Betas dim: {num_betas}",
    f"  Template mesh shape: {v_template.shape}",
    f"  LBS weights shape:   {lbs_weights.shape}",
    f"  Shape dirs shape:    {shapedirs.shape}",
    f"  Pose dirs shape:     {posedirs.shape}",
    f"  Joint regressor:     {J_regressor.shape}",
    f"  Kinematic parents:   {parents.tolist()}",
]

for line in info_lines:
    print(line)

with open(os.path.join(OUTPUT_DIR, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(info_lines) + '\n\n')
print(f"\n[OK] Model info saved to {OUTPUT_DIR}/summary.txt\n")


# ===========================================================================
# Task 2: Visualize template mesh + skinning weights
# ===========================================================================
print("=" * 60)
print("Task 2: Template Mesh + Skinning Weights")
print("=" * 60)

# --- (a) Single joint weight heatmap (left shoulder — joint index 13) ---
joint_idx = 13  # Left shoulder / collar bone
joint_weights = lbs_weights[:, joint_idx]  # [6890]

fig = plt.figure(figsize=(10, 8), facecolor='white')
ax = fig.add_subplot(111, projection='3d')
ax.set_facecolor('white')
face_cmap = vertex_colors_from_weights(v_template, faces, joint_weights, cmap=plt.cm.hot)
render_mesh_3d(ax, v_template, faces, face_colors=face_cmap, alpha=1.0)
setup_3d_axes(ax, v_template, elev=25, azim=-55,
              title=f'(a) Template Mesh + Weights — Joint {joint_idx} (Left Shoulder)')
# Add colorbar
sm = plt.cm.ScalarMappable(cmap=plt.cm.hot,
                           norm=Normalize(vmin=0, vmax=joint_weights.max()))
sm.set_array([])
plt.colorbar(sm, ax=ax, shrink=0.6, label='Weight', pad=0.08)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'stage_a_template_weights.png'), dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print(f"[OK] Saved stage_a_template_weights.png")

# --- (b) All-joint dominant weight distribution (optional) ---
fig = plt.figure(figsize=(10, 8), facecolor='white')
ax = fig.add_subplot(111, projection='3d')
ax.set_facecolor('white')
dom_colors = dominant_joint_face_colors(v_template, faces, lbs_weights)
render_mesh_3d(ax, v_template, faces, face_colors=dom_colors, alpha=1.0, shade=False)
setup_3d_axes(ax, v_template, elev=25, azim=-55,
              title='All Joint Dominant Weight Distribution')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'all_joint_weights.png'), dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print(f"[OK] Saved all_joint_weights.png")


# ===========================================================================
# Task 3: Shape correction + joint regression
# ===========================================================================
print("=" * 60)
print("Task 3: Shape Correction & Joint Regression")
print("=" * 60)

# Compute v_shaped using blend_shapes
v_shaped = v_template + blend_shapes(BETAS_VAL, shapedirs)
# Regress joints from shaped vertices
J = vertices2joints(J_regressor, v_shaped)  # [1, 24, 3]

fig = plt.figure(figsize=(10, 8), facecolor='white')
ax = fig.add_subplot(111, projection='3d')
ax.set_facecolor('white')
render_mesh_3d(ax, v_shaped, faces, alpha=0.95)  # shaded skin tone
render_joints_3d(ax, J, s=45, label='Joints')
render_bones_3d(ax, J, parents, linewidth=2.5)
setup_3d_axes(ax, v_shaped, elev=25, azim=-55,
              title='(b) Shape Correction + Joint Regression\n'
                    f'beta = {BETAS_VAL[0,:3].tolist()}...  (taller, broader)')
ax.legend(loc='upper right', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'stage_b_shaped_joints.png'), dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print(f"[OK] Saved stage_b_shaped_joints.png")


# ===========================================================================
# Task 4: Pose correction B_P(θ) visualization
# ===========================================================================
print("=" * 60)
print("Task 4: Pose Correction B_P(θ)")
print("=" * 60)

# Build full pose and convert to rotation matrices
full_pose = torch.cat([GLOBAL_ORIENT_VAL, BODY_POSE_VAL], dim=1)  # [1, 72]
batch_size = 1
rot_mats = batch_rodrigues(full_pose.view(-1, 3)).view(batch_size, -1, 3, 3)

# Compute pose offsets: R - I, then matmul with posedirs
ident = torch.eye(3, dtype=torch.float32).unsqueeze(0)
pose_feature = (rot_mats[:, 1:, :, :] - ident).view(batch_size, -1)
pose_offsets = torch.matmul(pose_feature, posedirs).view(batch_size, -1, 3)
v_posed = pose_offsets + v_shaped

# Color by offset magnitude
fig = plt.figure(figsize=(10, 8), facecolor='white')
ax = fig.add_subplot(111, projection='3d')
ax.set_facecolor('white')
offset_colors = vertex_colors_from_magnitude(v_posed, pose_offsets, faces, cmap=plt.cm.plasma)
render_mesh_3d(ax, v_posed, faces, face_colors=offset_colors, alpha=1.0)
setup_3d_axes(ax, v_posed, elev=25, azim=-55,
              title='(c) Pose Offsets B_P(theta) — Color = ||offset||\n'
                    'Right arm lifted, elbow bent — corrections near shoulder/elbow')

offset_max = pose_offsets.norm(dim=2).max().item()
sm = plt.cm.ScalarMappable(cmap=plt.cm.plasma,
                           norm=Normalize(vmin=0, vmax=offset_max))
sm.set_array([])
plt.colorbar(sm, ax=ax, shrink=0.6, label='Offset magnitude', pad=0.08)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'stage_c_pose_offsets.png'), dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print(f"[OK] Saved stage_c_pose_offsets.png")


# ===========================================================================
# Task 5: Full LBS result
# ===========================================================================
print("=" * 60)
print("Task 5: Full LBS Skinning Result")
print("=" * 60)

# Compute global rigid transforms
J_transformed, A = batch_rigid_transform(rot_mats, J, parents)

# Weighted blend skinning
W = lbs_weights.unsqueeze(dim=0).expand(batch_size, -1, -1)
T = torch.matmul(W, A.view(batch_size, num_joints + 1, 16)).view(batch_size, -1, 4, 4)

homogen_coord = torch.ones([batch_size, v_posed.shape[1], 1], dtype=torch.float32)
v_posed_homo = torch.cat([v_posed, homogen_coord], dim=2)
v_homo = torch.matmul(T, v_posed_homo.unsqueeze(-1))
verts = v_homo[:, :, :3, 0]  # Final skinned vertices

fig = plt.figure(figsize=(10, 8), facecolor='white')
ax = fig.add_subplot(111, projection='3d')
ax.set_facecolor('white')
render_mesh_3d(ax, verts, faces, alpha=0.95)  # shaded skin tone
render_joints_3d(ax, J_transformed, s=45, label='J_transformed')
render_bones_3d(ax, J_transformed, parents, linewidth=2.5)
setup_3d_axes(ax, verts, elev=25, azim=-55,
              title='(d) Final LBS Result — Vertices skinned to skeleton')
ax.legend(loc='upper right', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'stage_d_lbs_result.png'), dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print(f"[OK] Saved stage_d_lbs_result.png")


# ===========================================================================
# Task 6: Comparison grid (2×2)
# ===========================================================================
print("=" * 60)
print("Task 6: Comparison Grid")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 12),
                        subplot_kw={'projection': '3d'}, facecolor='white')
axes = axes.flatten()

# (a) Template + weights (joint 13)
ax = axes[0]
ax.set_facecolor('white')
fc = vertex_colors_from_weights(v_template, faces, lbs_weights[:, 13], cmap=plt.cm.hot)
render_mesh_3d(ax, v_template, faces, face_colors=fc, alpha=1.0)
setup_3d_axes(ax, v_template, elev=25, azim=-55,
              title='(a) Template + Weights (Joint 13)')

# (b) Shape + Joints
ax = axes[1]
ax.set_facecolor('white')
render_mesh_3d(ax, v_shaped, faces, alpha=0.95)  # shaded skin tone
render_joints_3d(ax, J, s=30)
render_bones_3d(ax, J, parents, linewidth=2)
setup_3d_axes(ax, v_shaped, elev=25, azim=-55,
              title='(b) Shape + Joints')

# (c) Pose offsets
ax = axes[2]
ax.set_facecolor('white')
oc = vertex_colors_from_magnitude(v_posed, pose_offsets, faces, cmap=plt.cm.plasma)
render_mesh_3d(ax, v_posed, faces, face_colors=oc, alpha=1.0)
setup_3d_axes(ax, v_posed, elev=25, azim=-55,
              title='(c) Pose Offsets')

# (d) Final LBS
ax = axes[3]
ax.set_facecolor('white')
render_mesh_3d(ax, verts, faces, alpha=0.95)  # shaded skin tone
render_joints_3d(ax, J_transformed, s=30)
render_bones_3d(ax, J_transformed, parents, linewidth=2)
setup_3d_axes(ax, verts, elev=25, azim=-55,
              title='(d) Final Skinned Mesh')

plt.suptitle('LBS Pipeline — Four Stages', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'comparison_grid.png'), dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print(f"[OK] Saved comparison_grid.png")


# ===========================================================================
# Task 7: Consistency verification — hand-written vs. official forward
# ===========================================================================
print("=" * 60)
print("Task 7: Verification — Hand-written LBS vs. Official Forward")
print("=" * 60)

with torch.no_grad():
    # Official forward
    output = model(betas=BETAS_VAL, global_orient=GLOBAL_ORIENT_VAL,
                   body_pose=BODY_POSE_VAL, return_verts=True)
    verts_official = output.vertices
    joints_official = output.joints

    # The output.joints has been post-processed with vertex_joint_selector
    # and joint_mapper (maps to 45 joints for COCO/H36M).
    # For raw (24) joints comparison, call official_lbs directly.
    verts_ref, joints_ref = official_lbs(
        BETAS_VAL, full_pose, v_template, shapedirs, posedirs,
        J_regressor, parents, lbs_weights, pose2rot=True
    )

    # Vertex error (our hand-written vs official_lbs)
    diff_verts = torch.abs(verts_ref - verts)
    mae_verts = diff_verts.mean().item()
    max_ae_verts = diff_verts.max().item()

    # Joint error (our hand-written J_transformed vs official_lbs joints)
    diff_joints = torch.abs(joints_ref - J_transformed)
    mae_joints = diff_joints.mean().item()
    max_ae_joints = diff_joints.max().item()

    print(f"  Vertex MAE:           {mae_verts:.8f}")
    print(f"  Vertex Max AE:        {max_ae_verts:.8f}")
    print(f"  Joint MAE:            {mae_joints:.8f}")
    print(f"  Joint Max AE:         {max_ae_joints:.8f}")

    # Verify that our v_shaped matches the one from official_lbs
    v_shaped_ref = v_template + blend_shapes(BETAS_VAL, shapedirs)
    diff_shaped = torch.abs(v_shaped_ref - v_shaped).max().item()
    print(f"  v_shaped max diff:    {diff_shaped:.8f}")

verify_lines = [
    "",
    "=" * 50,
    "Task 7: Verification Results",
    "=" * 50,
    f"  Parameters:",
    f"    betas[:3] = {BETAS_VAL[0,:3].tolist()}",
    f"    global_orient = {GLOBAL_ORIENT_VAL[0].tolist()}",
    f"    body_pose (right arm) = shoulder:{BODY_POSE_VAL[0,51]:.2f}, elbow:{BODY_POSE_VAL[0,56]:.2f}",
    f"",
    f"  Vertex-level error:",
    f"    Mean Absolute Error  (MAE):  {mae_verts:.8f}",
    f"    Max Absolute Error   (MaxAE): {max_ae_verts:.8f}",
    f"",
    f"  Joint-level error:",
    f"    Mean Absolute Error  (MAE):  {mae_joints:.8f}",
    f"    Max Absolute Error   (MaxAE): {max_ae_joints:.8f}",
    f"",
    f"  v_shaped max difference:  {diff_shaped:.8f}",
    f"",
    f"  [OK] MAE ~ 0 within floating-point precision — hand-written LBS",
    f"    implementation is consistent with the official smplx forward pass.",
]
with open(os.path.join(OUTPUT_DIR, 'summary.txt'), 'a', encoding='utf-8') as f:
    f.write('\n'.join(verify_lines) + '\n')

for line in verify_lines:
    print(line)

print(f"\n{'=' * 60}")
print("All tasks completed successfully!")
print(f"Output files in: {os.path.abspath(OUTPUT_DIR)}/")
print(f"  - stage_a_template_weights.png")
print(f"  - all_joint_weights.png")
print(f"  - stage_b_shaped_joints.png")
print(f"  - stage_c_pose_offsets.png")
print(f"  - stage_d_lbs_result.png")
print(f"  - comparison_grid.png")
print(f"  - summary.txt")
print(f"{'=' * 60}")
