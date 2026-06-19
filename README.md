# 计算机图形学实验八 — LBS 蒙皮

基于 SMPL 模型完成完整的 **Linear Blend Skinning (LBS)** 蒙皮过程可视化。

## 效果展示

### 四阶段对比图

![LBS Pipeline Comparison](outputs/comparison_grid.png)

### 姿态动画（选做）

![Pose Animation](outputs/animation.gif)

## 实验目标

1. 理解参数化人体模型中模板网格、形状参数、姿态参数、关节回归器和蒙皮权重之间的关系。
2. 理解 LBS 的四个阶段：
   - (a) 模板网格与蒙皮权重
   - (b) 形状校正 + 关节回归
   - (c) 姿态校正 $B_P(\theta)$
   - (d) 最终 LBS 蒙皮结果
3. 学会调用 SMPL 模型，手工展开 `lbs()` 中的关键中间量并可视化。
4. 验证手写 LBS 实现与官方前向结果的一致性。

## 实验原理

### LBS 四阶段

**阶段 (a)：模板网格与蒙皮权重**

初始状态为 T-pose 模板网格 $\bar{T}$，每个顶点带有一组对各关节的影响权重 $\mathcal{W}$。网格还没根据体型改变、也没根据姿态弯曲，但每个顶点已经知道"将来应该主要跟着哪些骨骼走"。

**阶段 (b)：形状校正 $B_S(\beta)$**

形状参数 $\beta$ 控制人物体型（高矮胖瘦、肩宽腿长等）。形状校正后：
$$T_{shape} = \bar{T} + B_S(\beta)$$

再由关节回归器从形状校正后的网格回归出关节位置：
$$J(\beta) = \mathcal{J}(T_{shape})$$

**阶段 (c)：姿态校正 $B_P(\theta)$**

人体弯曲时，肩膀、肘部、膝盖附近会出现额外的几何变化，仅靠骨骼刚体旋转无法表达。SMPL 在 LBS 前加入 pose blend shape：
$$T_P(\beta,\theta) = \bar{T} + B_S(\beta) + B_P(\theta)$$

其中 $B_P(\theta)$ 通过姿态旋转矩阵构造 `pose_feature = R - I`，再经 `posedirs` 线性映射得到。

**阶段 (d)：线性混合蒙皮**

$$v_i' = \sum_{k=1}^{K} w_{ik} \, G_k(\theta, J(\beta)) \begin{bmatrix} v_i^{posed} \\ 1 \end{bmatrix}$$

每个顶点不是只跟着一个关节走，而是跟着多个关节做加权平均后的变换 — 这就是 "Linear Blend Skinning" 名称的来源。

### 五个核心对象

| 变量 | 含义 |
|------|------|
| `v_template` | 模板顶点（T-pose 中性体型） |
| `v_shaped`  | 加形状形变后的顶点 |
| `J`         | 由 v_shaped 回归出的关节位置 |
| `v_posed`   | 加姿态校正后的顶点（尚未蒙皮） |
| `verts`     | 完成 LBS 之后的最终顶点 |

## 运行方法

### 环境要求

- Python 3.10+
- PyTorch >= 2.0
- smplx >= 0.1.28
- trimesh, matplotlib, numpy, scipy, imageio, pyrender

### 安装

```bash
pip install -r requirements.txt
```

### 下载模型文件

从[师大云盘](https://zhanghongwen.cn/cg)或 [SMPL 官网](https://smpl.is.tue.mpg.de) 下载 `SMPL_NEUTRAL.pkl`，放入 `data/smpl/` 目录。

### 运行

```bash
# 主实验（任务 1-7）
python lbs_experiment.py

# 选做：姿态动画
python animation.py
```

### 输出文件

```
outputs/
├── stage_a_template_weights.png   # 模板网格 + 单关节权重热力图
├── all_joint_weights.png          # 全关节主导权重分布图
├── stage_b_shaped_joints.png      # 形状校正 + 关节回归
├── stage_c_pose_offsets.png       # 姿态校正（偏移量着色）
├── stage_d_lbs_result.png         # 最终 LBS 蒙皮结果
├── comparison_grid.png            # 四阶段 2×2 对比图
├── animation.gif                  # 姿态动画（选做）
└── summary.txt                    # 模型信息 + 误差验证
```

## 项目结构

```
CG-8/
├── lbs_experiment.py     # 主实验脚本（任务 1-7）
├── animation.py          # 选做：姿态动画
├── README.md             # 项目说明
├── requirements.txt      # Python 依赖
├── .gitignore            # Git 忽略规则
├── data/
│   └── smpl/
│       └── SMPL_NEUTRAL.pkl  # 模型文件（需自行下载）
└── outputs/
    └── ...                # 生成的结果
```

## 思考题

### 任务 2：蒙皮权重

**Q1: 为什么一个顶点不只受一个关节影响？**

如果每个顶点只跟随单个关节，关节交界处（如肩部、胯部）就会出现裂缝或不自然的断裂。多关节加权能让皮肤在关节之间平滑过渡，使变形看起来自然。

**Q2: 如果一个顶点的权重几乎全给了某一个关节，会出现什么效果？**

该顶点会严格跟随那个关节做刚体运动，在关节弯曲处可能产生不自然的尖锐折痕，但不会出现裂缝。

**Q3: 如果权重分布很平均，又会出现什么效果？**

关节弯曲处会出现"糖纸效应"（candy-wrapper effect）或"塌陷"（collapsing）——顶点被多个方向互相矛盾的变换拉扯，导致体积收缩。

### 任务 3：形状校正与关节回归

**Q1: 为什么关节位置要从形状后的网格回归，而不是固定不变？**

因为体型变化会影响关节的空间位置。例如一个更高的人，髋关节的绝对位置也应更高；一个更胖的人，肩关节间距应更宽。关节位置必须与体型保持一致。

**Q2: 如果人物变胖/变瘦，肩、膝、髋等关节的大致位置会不会变化？**

会。变胖时关节间距增大（如两肩之间变宽），变高时关节的绝对高度变化。关节回归器 $\mathcal{J}$ 学习了这种从体型→关节位置的映射。

**Q3: v_template 与 v_shaped 的差别是什么？**

`v_template` 是 T-pose 中性体型的基础网格。`v_shaped` 是在模板上加入体型形变（通过 beta 系数和 shape directions 的线性组合）后的网格，反映了个体的体型特征（高矮胖瘦等）。

### 任务 4：姿态校正

**Q1: 为什么 LBS 之前还要加 pose corrective？**

纯 LBS 只做刚体变换的加权平均，无法表达肌肉膨胀、皮肤皱褶、肌腱突出等非线性几何变化。Pose blend shape 通过学习不同姿态下的顶点偏移来矫正这些缺失的细节。

**Q2: 如果去掉 pose_offsets，最终人体弯曲处会出现什么问题？**

肘部、膝盖、肩部等弯曲处会出现：
- 体积塌陷（关节弯曲时三角形网格自交或收缩）
- 缺乏肌肉膨胀效果
- 关节处的皮肤看起来像"吸管弯曲"

**Q3: v_shaped 与 v_posed 的本质区别是什么？**

`v_shaped` 仅包含体型形变（静止站立时的个体身材），`v_posed` 在此基础上还加入了由姿态引起的局部几何校正（如弯曲手臂时肘部的肌肉变形），但尚未真正将顶点绑定到骨骼上旋转。

### 任务 5：最终 LBS

**Q1: J 和 J_transformed 有什么区别？**

`J` 是在 rest pose 下的关节位置（由形状网格回归得到）。`J_transformed` 是经过运动学链刚体变换后的全局关节位置，反映了当前姿态下关节在世界空间中的实际位置。

**Q2: 为什么最终顶点要写成加权和，而不是只选择最大权重的关节？**

见任务 2 思考题——加权和保证了关节交界处的平滑过渡，避免裂缝和不自然变形。

## 验证结果

手写 LBS 与官方 `smplx.body_models.lbs()` 函数的输出完全一致：

| 指标 | 数值 |
|------|------|
| Vertex MAE | 0.00000000 |
| Vertex Max AE | 0.00000000 |
| Joint MAE | 0.00000000 |
| Joint Max AE | 0.00000000 |

误差为零（浮点精度内），说明手工展开的 LBS 实现与官方代码具有完全相同的行为。

## 技术栈

- **编程语言**：Python
- **深度学习框架**：PyTorch
- **人体模型**：SMPL (via smplx)
- **可视化**：Matplotlib 3D
- **动画导出**：imageio (GIF)

## 参考资料

- 课程主页：https://zhanghongwen.cn/cg
- SMPL 论文：Loper et al., "SMPL: A Skinned Multi-Person Linear Model", SIGGRAPH Asia 2015
- SMPL 官网：https://smpl.is.tue.mpg.de
- smplx GitHub：https://github.com/vchoutas/smplx
