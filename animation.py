"""
计算机图形学实验八 — 选做内容：姿态动画
============================================
固定 shape 参数，让右臂肘关节从 0 逐渐旋转到一定角度，生成动画 GIF。
观察权重区域如何随骨骼运动被平滑带动。
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Fix chumpy compatibility
import numpy as np
import inspect
if not hasattr(np, 'bool'): np.bool = np.bool_
if not hasattr(np, 'int'): np.int = np.int_
if not hasattr(np, 'float'): np.float = np.float64
if not hasattr(np, 'complex'): np.complex = np.complex128
if not hasattr(np, 'object'): np.object = np.object_
if not hasattr(np, 'unicode'): np.unicode = np.str_
if not hasattr(np, 'str'): np.str = np.str_
if not hasattr(inspect, 'getargspec'): inspect.getargspec = inspect.getfullargspec

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import imageio

import smplx
from smplx.body_models import lbs as official_lbs, blend_shapes
from smplx.lbs import vertices2joints, batch_rodrigues, batch_rigid_transform

# ===========================================================================
# Configuration
# ===========================================================================
MODEL_PATH = 'data'
OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_FRAMES = 30  # Number of animation frames
FPS = 10

# Fixed shape (slightly taller, broader)
BETAS_VAL = torch.tensor([[0.8, -0.4, 0.3, 0.1, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0]],
                         dtype=torch.float32)

# Global orientation (small turn for 3/4 view)
GLOBAL_ORIENT_VAL = torch.tensor([[0.0, 0.3, 0.0]], dtype=torch.float32)

# ===========================================================================
# Load model
# ===========================================================================
print("Loading SMPL model...")
model = smplx.create(model_path=MODEL_PATH, model_type='smpl', gender='neutral')
model.eval()

v_template = model.v_template
lbs_weights = model.lbs_weights
shapedirs = model.shapedirs
posedirs = model.posedirs
J_regressor = model.J_regressor
faces = model.faces_tensor
parents = model.parents

# Pre-compute shape
v_shaped = v_template + blend_shapes(BETAS_VAL, shapedirs)
J_rest = vertices2joints(J_regressor, v_shaped)

# ===========================================================================
# Render helper
# ===========================================================================
def shade_colors(face_colors, face_normals, light_dir=np.array([0.4, 0.6, 0.7]),
                 ambient=0.35, diffuse=0.65):
    """Apply Lambertian diffuse shading to face colors."""
    light = light_dir / np.linalg.norm(light_dir)
    nl = np.clip(np.dot(face_normals, light), 0.0, 1.0)
    shade = ambient + diffuse * nl
    shaded = face_colors.copy()
    shaded[:, :3] = shaded[:, :3] * shade[:, np.newaxis]
    return shaded


def render_animation_frame(vertices, joints, faces, parents, title='', elev=25, azim=-55):
    """Render a single frame and return the image as numpy array with shading."""
    verts_np = vertices.detach().cpu().numpy()
    if verts_np.ndim == 3:
        verts_np = verts_np[0]
    faces_np = faces.detach().cpu().numpy()
    joints_np = joints.detach().cpu().numpy()
    if joints_np.ndim >= 3:
        joints_np = joints_np.reshape(-1, 3)
    parents_np = parents.numpy()

    fig = plt.figure(figsize=(8, 8), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('white')

    # Mesh with diffuse shading
    tris = verts_np[faces_np]
    mesh = Poly3DCollection(tris, alpha=1.0, linewidth=0)
    # Base skin tone
    base_color = np.array([0.92, 0.78, 0.65, 1.0])
    face_colors = np.tile(base_color, (len(faces_np), 1))
    # Compute face normals and apply shading
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(e1, e2)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    length[length < 1e-10] = 1e-10
    normals = normals / length
    face_colors = shade_colors(face_colors, normals)
    mesh.set_facecolor(face_colors)
    mesh.set_edgecolor('none')
    ax.add_collection3d(mesh)

    # Joints
    ax.scatter(joints_np[:, 0], joints_np[:, 1], joints_np[:, 2],
               c='#e74c3c', s=40, zorder=10, edgecolors='#333333', linewidth=0.5)

    # Bones
    for j in range(len(joints_np)):
        p = int(parents_np[j])
        if p >= 0:
            ax.plot([joints_np[p, 0], joints_np[j, 0]],
                    [joints_np[p, 1], joints_np[j, 1]],
                    [joints_np[p, 2], joints_np[j, 2]],
                    color='#2c3e50', linewidth=2.5, zorder=3, solid_capstyle='round')

    # View setup
    mid = (verts_np.max(axis=0) + verts_np.min(axis=0)) / 2
    span = (verts_np.max(axis=0) - verts_np.min(axis=0)).max() / 2 * 1.3
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span, mid[2] + span)
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=12)
    ax.set_box_aspect([1, 1, 1])

    plt.tight_layout()

    # Render to image
    fig.canvas.draw()
    img = np.array(fig.canvas.renderer.buffer_rgba())
    plt.close(fig)
    return img


# ===========================================================================
# Animate: right elbow (body_pose index 19) rotating from 0 to ~90°
# ===========================================================================
# body_pose index for right elbow (SMPL joint 19): (19-1)*3 = 54, 55, 56
# Rotate around Z axis (index 56) from 0 to pi/2
ELBOW_IDX = 56  # Z-rotation of right elbow (body_pose index)
MAX_ANGLE = np.pi / 2  # 90 degrees

print(f"Generating {N_FRAMES} animation frames...")
frame_images = []

for i in range(N_FRAMES):
    t = i / (N_FRAMES - 1)  # 0 → 1
    angle = t * MAX_ANGLE

    # Build body pose
    body_pose = torch.zeros(1, 69, dtype=torch.float32)
    # Also lift the arm slightly at shoulder
    body_pose[0, 51] = np.pi / 4 * t  # right shoulder Y rotation
    body_pose[0, ELBOW_IDX] = angle   # right elbow Z rotation

    full_pose = torch.cat([GLOBAL_ORIENT_VAL, body_pose], dim=1)

    # LBS pipeline
    rot_mats = batch_rodrigues(full_pose.view(-1, 3)).view(1, -1, 3, 3)
    ident = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    pose_feature = (rot_mats[:, 1:, :, :] - ident).view(1, -1)
    pose_offsets = torch.matmul(pose_feature, posedirs).view(1, -1, 3)
    v_posed = pose_offsets + v_shaped

    J = vertices2joints(J_regressor, v_shaped)
    J_transformed, A = batch_rigid_transform(rot_mats, J, parents)

    W = lbs_weights.unsqueeze(dim=0).expand(1, -1, -1)
    num_j = J_regressor.shape[0]
    T = torch.matmul(W, A.view(1, num_j, 16)).view(1, -1, 4, 4)
    homogen_coord = torch.ones([1, v_posed.shape[1], 1], dtype=torch.float32)
    v_posed_homo = torch.cat([v_posed, homogen_coord], dim=2)
    v_homo = torch.matmul(T, v_posed_homo.unsqueeze(-1))
    verts = v_homo[:, :, :3, 0]

    # Render frame
    title = f'Pose Animation — Right Arm Bending (frame {i+1}/{N_FRAMES}, angle={angle:.2f} rad)'
    img = render_animation_frame(verts, J_transformed, faces, parents, title=title)
    frame_images.append(img)

    if (i + 1) % 5 == 0:
        print(f"  Rendered {i+1}/{N_FRAMES} frames...")

# ===========================================================================
# Save GIF
# ===========================================================================
gif_path = os.path.join(OUTPUT_DIR, 'animation.gif')
# Convert RGBA to RGB for GIF
frame_images_rgb = [img[:, :, :3] for img in frame_images]
imageio.mimsave(gif_path, frame_images_rgb, fps=FPS, loop=0)
print(f"\n[OK] Saved animation GIF to {gif_path}")
print(f"  Frames: {N_FRAMES}, FPS: {FPS}, Duration: {N_FRAMES/FPS:.1f}s")
