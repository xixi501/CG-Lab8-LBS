# 计算机图形学实验报告 —— 实验八：LBS 蒙皮

| 项目 | 内容 |
|------|------|
| **姓名** | 钟凯熙 |
| **学号** | 202411998311 |
| **专业** | 计算机科学与技术 |
| **课程名称** | 计算机图形学 |
| **实验名称** | LBS 蒙皮 |
| **授课教师** | 张鸿文 |
| **助教** | 张怡冉 |
| **课程主页** | [https://zhanghongwen.cn/cg](https://zhanghongwen.cn/cg) |
| **GitHub** | [https://github.com/xixi501/CG-Lab8-LBS](https://github.com/xixi501/CG-Lab8-LBS) |

---

## 一、实验目标

本实验基于 SMPL 模型完成一次完整的 **Linear Blend Skinning (LBS)** 蒙皮过程可视化。具体目标如下：

1. 理解参数化人体模型中模板网格、形状参数、姿态参数、关节回归器和蒙皮权重之间的关系。
2. 理解 LBS 的四个阶段：
   - (a) 模板网格 $\bar{T}$ 与蒙皮权重 $\mathcal{W}$
   - (b) 形状校正后网格 $\bar{T} + B_S(\beta)$ 以及关节 $J(\beta)$
   - (c) 姿态校正后网格 $T_P(\beta,\theta) = \bar{T} + B_S(\beta) + B_P(\theta)$
   - (d) 经过 LBS 之后的最终姿态结果
3. 学会调用 SMPL 模型，把官方 `lbs()` 实现中的关键中间量单独提取出来做可视化。
4. 手写 LBS 并与官方前向结果进行一致性验证。

**选做内容**：完成姿态动画——固定 shape 参数，让某一关节从 0 逐渐旋转到一定角度，生成 GIF 动画。

---

## 二、实验原理

### 2.1 LBS 四个阶段

**阶段 (a)：模板网格与蒙皮权重**

初始状态是模板人体网格 $\bar{T}$，通常处于 T-pose。每个顶点都带有一组对各关节的影响权重 $\mathcal{W}$。如果某个顶点更靠近手臂，那么它通常会更受肩、肘、腕等关节影响。这一步网格还没根据人物体型改变，也没根据姿态弯曲，但每个顶点已经知道"将来应该主要跟着哪些骨骼走"。

在 `lbs()` 实现中，最终每个顶点的 $4 \times 4$ 变换矩阵，就是由 `lbs_weights` 对各关节变换矩阵加权得到的。

**阶段 (b)：形状校正 $B_S(\beta)$**

形状参数 $\beta$ 控制"这个人长什么样"。高矮、胖瘦、肩宽、腿长等，都可以由形状空间中的若干系数表示。

形状校正后：
$$T_{shape} = \bar{T} + B_S(\beta)$$

再根据这个已经改变了体型的网格，利用关节回归器得到关节位置：
$$J(\beta) = \mathcal{J}(T_{shape})$$

实现思路为：
$$v_{shaped} = v_{template} + blend\_shapes(\beta, shapedirs)$$
$$J = vertices2joints(J\_regressor, v_{shaped})$$

**阶段 (c)：姿态校正 $B_P(\theta)$**

蒙皮并非把骨骼旋转一下、皮肤跟着转这么简单。人体在弯曲时，肩膀、肘部、膝盖附近会出现额外的几何变化，仅靠骨骼刚体旋转无法表达。所以 SMPL 在进入真正的 LBS 前，还会加入一项 pose blend shape：
$$T_P(\beta,\theta) = \bar{T} + B_S(\beta) + B_P(\theta)$$

实现思路是先把姿态参数转成旋转矩阵，再构造：
$$\text{pose\_feature} = R(\theta) - I$$

随后通过 `posedirs` 线性映射得到 `pose_offsets`，并加到 `v_shaped` 上形成 `v_posed`。

**阶段 (d)：线性混合蒙皮**

经过上述步骤，已得到了考虑形状的关节位置 $J(\beta)$、考虑姿态校正的顶点 $T_P(\beta,\theta)$ 以及每个顶点对各关节的权重 $\mathcal{W}$，之后进入真正的 LBS：
$$v_i' = \sum_{k=1}^{K} w_{ik} \, G_k(\theta, J(\beta)) \begin{bmatrix} v_i^{posed} \\ 1 \end{bmatrix}$$

其中 $G_k$ 是第 $k$ 个关节在运动学链上的全局刚体变换。每个顶点最终不是只跟着一个关节走，而是跟着多个关节做加权平均后的变换——这也是 "Linear Blend Skinning" 名字的来源。

### 2.2 五个核心对象

| 变量 | 含义 | 所在阶段 |
|------|------|----------|
| `v_template` | 模板顶点（T-pose 中性体型） | 阶段 (a) |
| `v_shaped`  | 加形状形变后的顶点 | 阶段 (b) |
| `J`         | 由 v_shaped 回归出的关节位置 | 阶段 (b) |
| `v_posed`   | 加姿态校正后的顶点（尚未蒙皮） | 阶段 (c) |
| `verts`     | 完成 LBS 之后的最终顶点 | 阶段 (d) |

### 2.3 LBS 计算流程图

```
v_template  ──→  + blend_shapes(betas, shapedirs)
                      │
                      v
                  v_shaped  ──→  vertices2joints(J_regressor, v_shaped)
                      │                              │
                      │                              v
                      │                           J (rest pose joints)
                      │
                      v
          + pose_offsets (matmul(pose_feature, posedirs))
                      │
                      v
                  v_posed  ──────────────────────────┐
                      │                              │
                      │                         batch_rigid_transform(rot_mats, J, parents)
                      │                              │
                      │                              v
                      │                    J_transformed, A (global transforms)
                      │                              │
                      └──────┬───────────────────────┘
                             │
                        matmul(W, A) → T (per-vertex 4×4 transforms)
                             │
                             v
                         verts = T @ [v_posed; 1]  (final skinned vertices)
```

---

## 三、实验环境

| 组件 | 版本 / 说明 |
|------|-------------|
| Python | 3.13.5 |
| PyTorch | 2.11.0 |
| smplx | 0.1.28 |
| NumPy | 2.1.3 |
| Matplotlib | 3.11.0 |
| Trimesh | 4.12.2 |
| ImageIO | 2.37.3 |
| 操作系统 | Windows 11 |

---

## 四、实验任务与结果

### 任务 1：加载 SMPL 模型，输出基础信息

使用 `smplx.create(model_path='data', model_type='smpl', gender='neutral')` 加载 SMPL 中性模型。

**模型基本信息：**

| 属性 | 数值 |
|------|------|
| 顶点数 (Vertices) | 6,890 |
| 面片数 (Faces) | 13,776 |
| 关节数 (Joints) | 23（24 个权重组含根节点） |
| Betas 维度 | 10 |
| 模板网格形状 | `[6890, 3]` |
| LBS 权重形状 | `[6890, 24]` |
| Shape directions | `[6890, 3, 10]` |
| Pose directions | `[207, 20670]` |
| Joint regressor | `[24, 6890]` |
| 运动学父节点 | `[-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]` |

### 任务 2：可视化模板网格与蒙皮权重

**(a) 单关节权重热力图**

选取左肩关节（索引 13），将其对所有顶点的影响权重以热力图形式可视化在模板网格上：

![模板网格 + 权重](outputs/stage_a_template_weights.png)

红色越深表示该区域受左肩关节影响越大，可见权重主要集中在左肩及左上臂附近，且在关节边界处平滑衰减。

**(b) 全关节主导权重分布图**

每个面片根据其"主导影响关节"分配颜色，颜色明暗表示该主导权重的强弱：

![全关节权重分布](outputs/all_joint_weights.png)

可以看到不同身体区域被不同关节主导控制，各关节的"势力范围"清晰可辨，且在交界区域呈现出平滑过渡。

### 任务 3：可视化形状校正与关节回归

设置非零 shape 参数 $\beta = [0.8, -0.4, 0.3, 0.1, -0.2, 0, 0, 0, 0, 0]$，使人物体型变高、肩宽增加。计算 `v_shaped` 并从其中回归关节 `J`：

![形状校正 + 关节](outputs/stage_b_shaped_joints.png)

图中红色点为回归出的关节位置，深红线段为骨骼连接。可以看到关节位置随体型变化而调整，分布在身体内部的合理位置。

### 任务 4：可视化姿态校正 $B_P(\theta)$

设置非零姿态参数：右手臂上台约 60°、右肘弯曲约 72°。计算 `pose_offsets` 并以颜色映射可视化偏移量大小：

![姿态校正](outputs/stage_c_pose_offsets.png)

颜色越亮表示姿态偏移量越大。可以看到姿态校正主要集中在肩部、肘部等弯曲关节附近，其余区域（如躯干、头部）几乎无影响。这验证了 $B_P(\theta)$ 是局部修正项。

### 任务 5：可视化完整 LBS 结果

完成运动学链刚体变换、权重加权、齐次坐标变换后，得到最终蒙皮顶点：

![最终 LBS](outputs/stage_d_lbs_result.png)

人体进入抬手弯肘姿态，关节和骨骼随姿态移动，网格顶点平滑跟随，皮肤无裂缝或塌陷。

### 任务 6：生成总对比图

将四个阶段排成 $2 \times 2$ 对比图：

![四阶段对比](outputs/comparison_grid.png)

| 子图 | 内容 |
|------|------|
| (a) | 模板网格 + 左肩关节权重热力图 |
| (b) | 形状校正后网格 + 回归的关节点 |
| (c) | 姿态校正偏移量（颜色=偏移大小） |
| (d) | 最终 LBS 蒙皮结果 + 骨骼 |

### 任务 7：手写 LBS 与官方前向结果一致性验证

使用与手写实现完全相同的 `betas`、`global_orient` 和 `body_pose`，调用官方 `lbs()` 函数得到 `verts_ref` 和 `joints_ref`，与手写结果逐顶点比较：

| 误差指标 | 数值 |
|----------|------|
| Vertex Mean Absolute Error | 0.00000000 |
| Vertex Max Absolute Error | 0.00000000 |
| Joint Mean Absolute Error | 0.00000000 |
| Joint Max Absolute Error | 0.00000000 |

**结论：** 手写 LBS 实现与官方 `smplx.body_models.lbs()` 函数输出完全一致，误差为零（浮点精度范围内），验证通过。

---

### 选做内容：姿态动画

固定 shape 参数，让右臂从自然下垂状态逐渐弯肘抬手（0° → 90°），生成 30 帧动画：

![姿态动画](outputs/animation.gif)

从动画中可以清楚观察到：肘关节弯曲时，上臂和前臂区域的顶点权重平滑过渡，关节交界处的皮肤自然形变，没有出现裂缝或塌陷——这正是 LBS 多关节加权平均的效果。

---

## 五、思考题

### 任务 2：蒙皮权重

**Q1：为什么一个顶点不只受一个关节影响？**

> 如果每个顶点只跟随单个关节，关节交界处（如肩部、胯部）就会出现裂缝或不自然的断裂。多关节加权能让皮肤在关节之间平滑过渡，使变形看起来自然且连续。

**Q2：如果一个顶点的权重几乎全给了某一个关节，会出现什么效果？**

> 该顶点会严格跟随那个关节做刚体运动，在关节弯曲处可能产生不自然的尖锐折痕（类似硬质塑料弯曲），但不会出现裂缝。

**Q3：如果权重分布很平均，又会出现什么效果？**

> 关节弯曲处会出现"糖纸效应"（candy-wrapper effect）或"塌陷"（collapsing）——顶点被多个方向互相矛盾的变换拉扯，导致体积明显收缩。这也是 LBS 的已知缺陷之一（在 SMPL 中通过 pose blend shape 部分缓解）。

### 任务 3：形状校正与关节回归

**Q1：为什么关节位置要从形状后的网格回归，而不是固定不变？**

> 体型变化会影响关节的空间位置。例如一个更高的人，髋关节的绝对高度也应更高；一个更胖的人，肩关节间距应更宽。如果关节位置固定，骨骼与皮肤的对应关系就会出错。

**Q2：如果人物变胖/变瘦，肩、膝、髋等关节的大致位置会不会变化？**

> 会。变胖时关节间距增大（如两肩之间变宽），变高时关节的绝对高度变化。关节回归器 $\mathcal{J}$ 是通过监督学习训练得到的，学习了从体型 → 关节位置的映射关系。

**Q3：v_template 与 v_shaped 的差别是什么？**

> `v_template` 是 T-pose 中性体型的基础网格，是统计意义上的"平均人"。`v_shaped` 是在模板上加入体型形变（通过 beta 系数和 shape directions 的线性组合）后的网格，反映了个体的体型特征（高矮胖瘦、肩宽腿长等），但依然处于 T-pose 姿态。

### 任务 4：姿态校正

**Q1：为什么 LBS 之前还要加 pose corrective？**

> 纯 LBS 只做刚体变换的加权平均，无法表达肌肉膨胀、皮肤皱褶、肌腱突出等非线性几何变化。Pose blend shape 通过学习不同姿态下的顶点偏移来矫正这些缺失的细节，使变形更接近真实人体。

**Q2：如果去掉 pose_offsets，最终人体弯曲处会出现什么问题？**

> 肘部、膝盖、肩部等弯曲处会出现：(1) 体积塌陷（关节弯曲时三角形网格自交或收缩）；(2) 缺乏肌肉膨胀效果（真实手臂弯肘时肱二头肌会隆起）；(3) 关节处的皮肤看起来像"吸管弯曲"（缺乏自然的皮肤皱褶）。

**Q3：v_shaped 与 v_posed 的本质区别是什么？**

> `v_shaped` 仅包含体型形变（反映个体身材差异），`v_posed` 在此基础上还加入了由姿态引起的局部几何校正（如弯曲手臂时肘部和肩部的肌肉变形）。但 `v_posed` 尚未真正将顶点绑定到骨骼上旋转——它仍然是 T-pose 附近的一个"修正过的静止网格"。

### 任务 5：最终 LBS

**Q1：J 和 J_transformed 有什么区别？**

> `J` 是在 rest pose（T-pose）下的关节位置，由形状校正后的网格回归得到，反映了个体的体型信息。`J_transformed` 是经过前向运动学链（FK）刚体变换后的全局关节位置，反映了当前姿态下关节在世界空间中的实际位置。

**Q2：为什么最终顶点要写成加权和，而不是只选择最大权重的关节？**

> 如果只选择最大权重关节（称为 "hard skinning" 或 "rigid skinning"），关节交界处会产生不连续的裂缝。加权和（"smooth skinning"）使得关节过渡区域平滑变形，这也是 LBS 名称中"Linear Blend"的含义。

---

## 六、项目结构

```
CG-Lab8-LBS/
├── lbs_experiment.py          # 主实验脚本（任务 1-7）
├── animation.py               # 选做：姿态动画
├── README.md                  # 本实验报告
├── requirements.txt           # Python 依赖
├── .gitignore                 # Git 忽略规则
├── data/smpl/                 # SMPL 模型文件（需自行下载）
└── outputs/
    ├── stage_a_template_weights.png
    ├── all_joint_weights.png
    ├── stage_b_shaped_joints.png
    ├── stage_c_pose_offsets.png
    ├── stage_d_lbs_result.png
    ├── comparison_grid.png
    ├── animation.gif
    └── summary.txt
```

## 七、运行方法

### 环境配置

```bash
pip install -r requirements.txt
```

### 模型下载

从 [师大云盘](https://zhanghongwen.cn/cg) 或 [SMPL 官网](https://smpl.is.tue.mpg.de) 下载 `SMPL_NEUTRAL.pkl`，放入 `data/smpl/` 目录。

### 运行

```bash
python lbs_experiment.py    # 主实验（必做任务 1-7）
python animation.py         # 选做：姿态动画
```

---

## 八、讨论与总结

本次实验通过 SMPL 模型完整实现了 LBS 蒙皮全流程，得到以下关键认识：

1. **LBS 是一个多阶段管线**：从模板网格到最终蒙皮结果，需要依次经过形状校正、关节回归、姿态校正和线性混合蒙皮四个阶段。每个阶段都有明确的物理和几何意义。

2. **蒙皮权重是核心数据**：在模型加载时，每个顶点 24 维的蒙皮权重就已确定。它决定了顶点与各关节的"绑定关系"，是后续所有变形计算的基础。

3. **Pose blend shape 不可或缺**：实验可视化清晰地展示了姿态校正主要集中在关节弯曲处。如果没有这一项，关节附近的变形会非常不自然。

4. **关节回归是体型自适应的关键**：不同体型的人，关节位置会变化。通过 $\mathcal{J}$ 回归器从形状网格中计算关节位置，保证了骨骼与皮肤的对应关系始终正确。

5. **手写实现与官方完全一致**：MAE = 0 验证了对 LBS 算法理解正确，也说明 `smplx` 的实现是确定性的、可重现的。

6. **选做动画展示了 LBS 的优势**：从动画中可以直观看到，随着关节旋转，皮肤区域平滑跟随，关节过渡区域自然形变——这正是多关节加权平均的效果。

## 九、参考资料

- 课程主页：[https://zhanghongwen.cn/cg](https://zhanghongwen.cn/cg)
- SMPL 论文：Loper et al., "SMPL: A Skinned Multi-Person Linear Model", SIGGRAPH Asia 2015
- SMPL 官网：[https://smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de)
- smplx GitHub：[https://github.com/vchoutas/smplx](https://github.com/vchoutas/smplx)
