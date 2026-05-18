# 固定相机四旋翼视觉保持与成像质量约束强化学习理论文档（最终版 v5）

## 0. 文档定位

本文档是“固定相机四旋翼无人机视觉保持与成像质量约束强化学习研究”的最终理论方案版本。前序版本完成了从理论设想到仿真实验框架，再到 Flightmare 平台方案、Method F 公平性修正和安全过滤器分层的逐步收敛。最终版将研究方案固定为：

\[
\boxed{
\text{Flightmare}
+
\text{fixed body-mounted camera}
+
\text{structured observation}
+
\text{outer visual-keeping RL}
+
\text{SO(3) inner controller}
+
\text{Lagrangian RL}
+
\text{analytical / robust safety filter}
}
\]

本文档仍属于理论研究与仿真实验规格设计，不直接给出代码实现，也不以真实飞行部署为当前目标。其目标是形成一套可以支撑开题报告、硕士论文实验章节、仿真论文初稿和后续 Flightmare 实验建设的完整理论依据。

---

## 1. 研究问题定义

### 1.1 场景描述

考虑一架四旋翼无人机在空中执行动态目标视觉保持任务。无人机搭载一个固定相机，相机刚性安装在机体上，没有云台，因此相机光轴由无人机机体姿态直接决定。

目标物体初始位于相机图像中心。实验开始后，目标经历如下运动阶段：

\[
\text{静止初始}
\rightarrow
\text{匀加速}
\rightarrow
\text{匀速}
\rightarrow
\text{减速}
\rightarrow
\text{重新静止}
\]

无人机需要全程满足：

1. 目标始终处于相机安全视场内；
2. 目标成像质量不低于合格线；
3. 图像平面目标运动不能出现过大瞬时扰动；
4. 无人机运动满足四旋翼物理约束；
5. 策略在不同目标运动、初始状态和视觉条件下具有一定泛化能力。

### 1.2 核心问题

该问题不是普通 UAV tracking，也不是单纯 visual servoing，而是：

\[
\boxed{
\text{姿态—成像耦合下的固定相机四旋翼安全视觉保持问题}
}
\]

核心矛盾是：

\[
\text{四旋翼为了追踪目标必须改变姿态}
\]

而：

\[
\text{固定相机光轴由四旋翼姿态决定}
\]

因此，姿态 \(R_U\) 同时影响：

\[
\text{无人机加速度方向}
\]

和：

\[
\text{相机光轴方向}
\]

这导致目标运动、四旋翼姿态、图像平面投影和成像质量之间形成强耦合。

---

## 2. 研究目标

本研究目标可以表述为：

> 在 Flightmare 仿真环境中，构建固定相机四旋翼动态目标视觉保持任务。通过结构化观测、外层安全强化学习策略和 SO(3) 内层控制器，研究四旋翼姿态—固定相机成像耦合、高度—视场—分辨率权衡以及成像质量约束对策略行为的影响。通过 reward-only RL、Lagrangian RL、oracle shield、analytical shield 和 robust shield 的系统对比，验证显式安全与成像质量约束是否能够降低视场违规、质量违规和图像运动风险，从而形成满足视觉安全与成像质量要求的动态决策规律。

简化表述为：

\[
\boxed{
\text{目标不是让无人机简单追上目标，而是让固定相机持续看得见、看得稳、看得清。}
}
\]

---

## 3. 平台选择：Flightmare

### 3.1 主平台

当前阶段主平台暂定为：

\[
\boxed{
\text{Flightmare}
}
\]

其角色是：

\[
\text{四旋翼动力学仿真}
+
\text{固定相机视觉渲染}
+
\text{强化学习训练接口}
+
\text{对照实验与消融实验}
\]

选择 Flightmare 的原因是：

1. 面向四旋翼仿真；
2. 支持 Unity 渲染；
3. 支持动力学仿真；
4. 支持相机传感器；
5. 支持 Gym-style RL 接口；
6. 适合大量 episode 采样；
7. 比 Gazebo 更适合作为第一阶段 RL 训练与理论机制验证平台。

### 3.2 Gazebo 的定位

Gazebo 不作为第一阶段训练主平台，而作为后续控制链路验证平台：

\[
\boxed{
\text{Gazebo}
\rightarrow
\text{PX4/ROS 系统级验证}
}
\]

即：

\[
\text{Flightmare：训练与机制验证}
\]

\[
\text{Gazebo：后续飞控链路验证}
\]

---

## 4. Flightmare 中固定相机的理论对应

固定相机外参定义为：

\[
T_{CB}=[R_{CB},p_{CB}]
\]

其中：

- \(R_{CB}\)：机体系到相机系的固定旋转；
- \(p_{CB}\)：相机相对机体系的固定位置。

Flightmare 中可以通过相机相对位姿接口表示固定机体系相机。其理论对应关系为：

\[
p_{CB} \leftrightarrow B\_r\_{BC}
\]

\[
R_{CB} \leftrightarrow R\_{BC}
\]

目标在相机坐标系下的位置为：

\[
p_T^C =
R_{CB}^{T}
R_U^{T}
(p_T-p_U)
+
p_{CB}
\]

其中：

- \(p_U\)：无人机位置；
- \(R_U\)：无人机姿态；
- \(p_T\)：目标位置；
- \(p_T^C=[X_C,Y_C,Z_C]^T\)：目标在相机坐标系中的位置。

图像投影为：

\[
u =
f_x\frac{X_C}{Z_C}+c_x
\]

\[
v =
f_y\frac{Y_C}{Z_C}+c_y
\]

因此目标图像坐标是复合函数：

\[
y_t=
\begin{bmatrix}
u_t\\
v_t
\end{bmatrix}
=
h_{\text{img}}
(
p_U,
R_U,
p_T,
R_{CB},
p_{CB},
K
)
\]

---

## 5. 四旋翼动力学模型

四旋翼状态定义为：

\[
x_U=
[
p_U,
v_U,
R_U,
\Omega_U
]
\]

其中：

- \(p_U\in\mathbb{R}^3\)：位置；
- \(v_U\in\mathbb{R}^3\)：速度；
- \(R_U\in SO(3)\)：姿态旋转矩阵；
- \(\Omega_U\in\mathbb{R}^3\)：机体系角速度。

动力学为：

\[
\dot p_U=v_U
\]

\[
m\dot v_U=mg e_3-fR_Ue_3+d_f
\]

\[
\dot R_U=R_U\hat{\Omega}_U
\]

\[
J\dot{\Omega}_U
=
\tau-\Omega_U\times J\Omega_U+d_\tau
\]

其中：

- \(m\)：无人机质量；
- \(J\)：转动惯量矩阵；
- \(f\)：总推力；
- \(\tau\)：控制力矩；
- \(d_f,d_\tau\)：扰动项。

物理约束为：

\[
f_{\min}\leq f_t\leq f_{\max}
\]

\[
\|\tau_t\|\leq\tau_{\max}
\]

\[
\|\Omega_U(t)\|\leq\Omega_{\max}
\]

\[
z_{\min}\leq z_U(t)\leq z_{\max}
\]

\[
R_U(t)\in SO(3)
\]

---

## 6. 目标运动模型

目标状态定义为：

\[
x_T=
[
p_T,
v_T,
a_T,
\sigma_T
]
\]

其中：

\[
\sigma_T
\in
\{
\text{initial static},
\text{accelerating},
\text{constant velocity},
\text{decelerating},
\text{final static}
\}
\]

目标动力学为：

\[
\dot p_T=v_T
\]

\[
\dot v_T=a_T(\sigma_T,t)
\]

其中：

\[
a_T(\sigma_T,t)
=
\begin{cases}
0, & \sigma_T=\text{initial static}\\
a_0, & \sigma_T=\text{accelerating}\\
0, & \sigma_T=\text{constant velocity}\\
-a_d, & \sigma_T=\text{decelerating}\\
0, & \sigma_T=\text{final static}
\end{cases}
\]

目标运动族为：

\[
\mathcal{T}
=
\{
a_0,
a_d,
v_{\max},
T_{\text{acc}},
T_{\text{const}},
T_{\text{dec}},
\mathbf{d}_{motion}
\}
\]

仿真评价不只针对单一轨迹，而应针对目标运动分布进行测试。

---

## 7. 姿态—成像敏感性分析

定义目标相对位置：

\[
r=p_T-p_U
\]

目标在相机坐标系中：

\[
p_C=
R_{CB}^{T}R_U^{T}r+p_{CB}
\]

对于小姿态扰动 \(\delta\theta\in\mathbb{R}^3\)，有：

\[
R_U^T(\delta\theta)
\approx
(I-\hat{\delta\theta})R_U^T
\]

因此：

\[
\delta p_C
\approx
-
R_{CB}^{T}
\hat{\delta\theta}
R_U^Tr
\]

设：

\[
p_C=[X_C,Y_C,Z_C]^T
\]

图像投影微分为：

\[
\delta u
=
f_x
\frac{
Z_C\delta X_C-X_C\delta Z_C
}{
Z_C^2
}
\]

\[
\delta v
=
f_y
\frac{
Z_C\delta Y_C-Y_C\delta Z_C
}{
Z_C^2
}
\]

写成矩阵形式：

\[
\delta y
=
J_{\text{proj}}(p_C)
\delta p_C
\]

其中：

\[
J_{\text{proj}}(p_C)
=
\begin{bmatrix}
\frac{f_x}{Z_C} & 0 & -\frac{f_xX_C}{Z_C^2}\\
0 & \frac{f_y}{Z_C} & -\frac{f_yY_C}{Z_C^2}
\end{bmatrix}
\]

于是：

\[
\delta y
\approx
-
J_{\text{proj}}(p_C)
R_{CB}^{T}
\hat{\delta\theta}
R_U^Tr
\]

该式说明目标图像坐标对机体姿态扰动具有显式敏感性。

当：

\[
Z_C\downarrow
\]

有：

\[
\|J_{\text{proj}}(p_C)\|\uparrow
\]

即低空近距时，姿态扰动会导致更大的像素偏移。这正是固定相机四旋翼视觉保持问题区别于普通位置跟踪问题的理论依据。

---

## 8. 成像质量模型

综合成像质量定义为：

\[
Q_t=
\mathcal{Q}
(
A_{\text{px}},
Z_C,
\alpha,
\dot u,
\dot v,
\omega_C,
O_t,
C_t
)
\]

也可以写为：

\[
Q_t
=
w_1Q_{\text{res}}
+
w_2Q_{\text{center}}
+
w_3Q_{\text{blur}}
+
w_4Q_{\text{view}}
+
w_5Q_{\text{occlusion}}
+
w_6Q_{\text{contrast}}
\]

### 8.1 分辨率质量

目标像素面积近似为：

\[
A_{\text{px}}
\propto
\frac{f_xf_yA_T}{Z_C^2}
\]

约束为：

\[
A_{\text{px}}\geq A_{\min}
\]

### 8.2 图像中心误差

\[
e_{\text{img}}
=
\begin{bmatrix}
\frac{u-c_x}{W/2}\\
\frac{v-c_y}{H/2}
\end{bmatrix}
\]

### 8.3 图像速度与模糊

\[
V_{\text{img}}
=
\sqrt{\dot u^2+\dot v^2}
\]

\[
B_t=t_{\text{exp}}V_{\text{img}}
\]

约束为：

\[
B_t\leq B_{\max}
\]

### 8.4 视角质量

设相机光轴方向为 \(b_C\)，观测夹角为：

\[
\alpha=
\arccos
\left(
\frac{
b_C^T(p_T-p_U)
}{
\|p_T-p_U\|
}
\right)
\]

约束为：

\[
\alpha\leq\alpha_{\max}
\]

---

## 9. 观测层级设计

### 9.1 Level 0：Oracle geometry observation

由几何真值计算：

\[
(u_t,v_t)
=
h_{\text{img}}(p_U,R_U,p_T,T_{CB},K)
\]

并进一步计算：

\[
A_{\text{px}},Z_C,\alpha,V_{\text{img}},B_t,Q_t
\]

Level 0 用于控制机制验证，不声称解决真实目标检测问题。

用途：

\[
\text{主实验：H1-H5 验证}
\]

### 9.2 Level 1：Noisy detection observation

在几何真值基础上加入噪声、延迟、丢帧：

\[
\tilde u_t=u_t+\epsilon_u
\]

\[
\tilde v_t=v_t+\epsilon_v
\]

\[
\epsilon_u,\epsilon_v\sim\mathcal{N}(0,\sigma_{\text{px}}^2)
\]

检测延迟：

\[
\tilde y_t=y_{t-\Delta}
\]

丢帧概率：

\[
P(\tilde y_t=\varnothing)=p_{\text{drop}}
\]

Level 1 用于鲁棒性验证。

### 9.3 Level 2：Image-based detection observation

从 RGB 图像中估计：

\[
I_t
\rightarrow
\hat u_t,\hat v_t,\hat A_{\text{px},t}
\]

Level 2 作为后续扩展，不作为当前主线。

### 9.4 最终推荐观测路线

\[
\boxed{
\text{Level 0}
\rightarrow
\text{Level 1}
\rightarrow
\text{Level 2}
}
\]

也即：

\[
\text{先验证控制机制，再验证感知鲁棒性，最后扩展到图像观测。}
\]

---

## 10. 外层 RL 策略与内层控制器

### 10.1 外层 RL 策略

主线不采用端到端底层控制：

\[
\pi_\theta(o_t)\not\rightarrow[f_t,\tau_t]
\]

而采用外层视觉保持策略：

\[
\pi_\theta(o_t)\rightarrow a_t^{RL}
\]

推荐动作形式为：

\[
a_t^{RL}
=
[
v_x^d,
v_y^d,
v_z^d,
\dot\psi^d
]
\]

即由 RL 输出期望速度和期望偏航角速度。

另一种解释性动作形式为：

\[
a_t^{RL}
=
[
\Delta z^d,
\Delta d_{\text{view}}^d,
\Delta \psi^d,
\Delta \alpha_{\text{view}}^d
]
\]

最终主线优先采用：

\[
\boxed{
[v_x^d,v_y^d,v_z^d,\dot\psi^d]
}
\]

原因：

1. 连续动作空间适合 SAC/PPO；
2. 比底层推力力矩更稳定；
3. 比视觉调度量更容易接入内层控制；
4. 仍能体现高度、姿态和成像质量之间的耦合。

### 10.2 内层 SO(3) 几何控制器

内层控制器将期望状态转化为四旋翼底层输入：

\[
[
p_U^d,
v_U^d,
R_U^d,
\Omega_U^d
]
\rightarrow
[
f_t,\tau_t
]
\]

位置误差：

\[
e_p=p_U-p_U^d
\]

速度误差：

\[
e_v=v_U-v_U^d
\]

期望合力：

\[
F_d
=
-k_pe_p
-k_ve_v
+
mg e_3
+
m\dot v_U^d
\]

期望机体 \(z\) 轴：

\[
b_{3d}
=
\frac{F_d}{\|F_d\|}
\]

构造期望姿态：

\[
R_d\in SO(3)
\]

姿态误差：

\[
e_R
=
\frac{1}{2}
(
R_d^TR_U
-
R_U^TR_d
)^\vee
\]

角速度误差：

\[
e_\Omega
=
\Omega_U
-
R_U^TR_d\Omega_d
\]

控制输入：

\[
f=
F_d^TR_Ue_3
\]

\[
\tau
=
-k_Re_R
-k_\Omega e_\Omega
+
\Omega_U\times J\Omega_U
-
J
(
\hat{\Omega}_UR_U^TR_d\Omega_d
-
R_U^TR_d\dot\Omega_d
)
\]

内层控制器不是本文创新点，而是作为稳定、可解释的执行层，使外层 RL 能专注于视觉保持和成像质量调节。

---

## 11. 安全约束系统

### 11.1 安全视场

\[
\mathcal{F}_{safe}
=
\{
(u,v)
\mid
u_{\min}\leq u\leq u_{\max},
v_{\min}\leq v\leq v_{\max}
\}
\]

其中：

\[
u_{\min}=\rho W,\quad u_{\max}=(1-\rho)W
\]

\[
v_{\min}=\rho H,\quad v_{\max}=(1-\rho)H
\]

### 11.2 成像质量约束

\[
Q_t\geq Q_{\min}
\]

### 11.3 像素面积约束

\[
A_{\text{px}}\geq A_{\min}
\]

### 11.4 图像运动约束

\[
B_t\leq B_{\max}
\]

或：

\[
V_{\text{img}}\leq V_{\text{img,max}}
\]

### 11.5 四旋翼物理约束

\[
x_U\in\mathcal{X}_{quad}
\]

\[
u_t\in\mathcal{U}_{quad}
\]

---

## 12. 强化学习方法组

最终实验组固定为：

| 组别 | 名称 | 说明 |
|---|---|---|
| A | Position Tracking | 普通位置跟踪 |
| B | Visual Servoing | 图像中心伺服 |
| C | Quality-aware Rule | 成像质量感知规则策略 |
| D | Reward-only RL | 纯奖励 SAC/PPO |
| E | Lagrangian RL | 带约束代价的 SAC/PPO |
| F1 | Oracle Shield | Flightmare 真模型上界 |
| F2 | Analytical Shield | 正式主方法 |
| F3 | Robust Shield | 鲁棒扩展方法 |

其中：

\[
\boxed{
F1 \text{ 只作为 oracle upper bound，不作为公平主方法。}
}
\]

正式主比较为：

\[
A,B,C,D,E,F2,F3
\]

---

## 13. Reward-only RL：Method D

Method D 使用普通强化学习目标：

\[
\max_\pi
\mathbb{E}
\left[
\sum_t
\gamma^tr_t
\right]
\]

奖励函数为：

\[
r_t=
r_{\text{center}}
+
r_{\text{quality}}
+
r_{\text{motion}}
+
r_{\text{attitude}}
+
r_{\text{effort}}
\]

其中：

\[
r_{\text{center}}
=
-
e_{\text{img}}^TW_ee_{\text{img}}
\]

\[
r_{\text{quality}}
=
-
[Q_{\min}-Q_t]_+^2
\]

\[
r_{\text{motion}}
=
-
V_{\text{img}}^2
\]

\[
r_{\text{attitude}}
=
-
\Omega_U^TW_\Omega\Omega_U
-
d_R(R_U,R_U^{ref})^2
\]

\[
r_{\text{effort}}
=
-
u_t^TW_uu_t
\]

Method D 用于验证：

> 仅依赖奖励惩罚是否仍会出现低频高风险违规事件。

---

## 14. Lagrangian RL：Method E

Method E 采用约束强化学习形式：

\[
\max_\pi J_R(\pi)
\]

subject to：

\[
J_{C_i}(\pi)\leq d_i
\]

构造拉格朗日函数：

\[
\mathcal{L}(\pi,\lambda)
=
J_R(\pi)
-
\sum_i
\lambda_i
(
J_{C_i}(\pi)-d_i
)
\]

其中约束代价包括：

\[
C_{\text{FOV}},
C_Q,
C_A,
C_B,
C_z,
C_\Omega,
C_u
\]

Method E 的作用是验证：

> 训练层面的约束学习是否能显著降低平均违规率。

但 Method E 不能保证每一步都安全，因此需要 Method F。

---

## 15. Safety Filter：Method F

Method F 的基本形式为：

\[
a_t^{safe}
=
\arg\min_a
\|a-a_t^{RL}\|^2
\]

subject to：

\[
h_{\text{img}}(f_{\text{pred}}(\hat x_t,a))
\in
\mathcal{F}_{safe}
\]

\[
Q(f_{\text{pred}}(\hat x_t,a))\geq Q_{\min}
\]

\[
B(f_{\text{pred}}(\hat x_t,a))\leq B_{\max}
\]

\[
A_{\text{px}}(f_{\text{pred}}(\hat x_t,a))\geq A_{\min}
\]

关键问题是：

\[
f_{\text{pred}}
\]

不能不加说明地使用 Flightmare 真动力学，否则会形成 oracle 方法。最终版将 Method F 分为 F1/F2/F3。

---

## 16. F1：Oracle Simulator Shield

F1 使用 Flightmare 真模型或仿真器内部状态：

\[
\hat x_{t+1}
=
f_{\text{Flightmare}}(x_t^{true},a_t)
\]

然后检查未来一步约束。

F1 的定位是：

\[
\boxed{
\text{oracle upper bound}
}
\]

它回答：

> 如果安全过滤器拥有准确动力学和真实状态，理论上能达到什么安全上限？

F1 不参与公平主方法排名，不能声称是实际可用方法。

---

## 17. F2：Analytical Model-based Safety Filter

F2 是正式主方法。

它使用解析预测模型：

\[
\hat x_{t+1}
=
f_{\text{ana}}(\hat x_t,a_t)
\]

其中 \(\hat x_t\) 是当前可观测或可估计状态，而不是仿真器隐藏真值。

四旋翼预测模型为：

\[
\dot p_U=v_U
\]

\[
m\dot v_U=mg e_3-fR_Ue_3
\]

\[
\dot R_U=R_U\hat\Omega_U
\]

\[
J\dot\Omega_U=\tau-\Omega_U\times J\Omega_U
\]

目标预测为：

\[
\hat p_{T,t+1}
=
\hat p_{T,t}
+
\hat v_{T,t}\Delta t
+
\frac{1}{2}\hat a_{T,t}\Delta t^2
\]

\[
\hat v_{T,t+1}
=
\hat v_{T,t}
+
\hat a_{T,t}\Delta t
\]

再通过：

\[
\hat y_{t+1}
=
h_{\text{img}}(\hat x_{t+1})
\]

检查约束。

F2 是公平主方法，因为它不使用仿真器隐藏真值或目标未来真值。

---

## 18. F3：Robust Analytical Safety Filter

F3 在 F2 基础上考虑模型误差：

\[
x_{t+1}
\in
f_{\text{ana}}(\hat x_t,a_t)
\oplus
\mathcal{W}
\]

其中 \(\mathcal{W}\) 表示：

1. 动力学建模误差；
2. 目标预测误差；
3. 检测噪声；
4. 执行误差；
5. 延迟误差。

将安全集合保守收缩：

\[
\mathcal{F}_{safe}^{robust}
\subset
\mathcal{F}_{safe}
\]

\[
Q_{\min}^{robust}>Q_{\min}
\]

\[
B_{\max}^{robust}<B_{\max}
\]

\[
A_{\min}^{robust}>A_{\min}
\]

F3 用于验证：

> 在预测不完美的情况下，显式安全过滤是否仍能保持较低违规率。

---

## 19. Lagrangian 与 Safety Filter 的关系

二者作用不同：

\[
\boxed{
\text{Lagrangian RL：训练层面的长期约束学习}
}
\]

\[
\boxed{
\text{Safety Filter：执行层面的即时动作修正}
}
\]

因此最终主方法可以写成：

\[
\boxed{
\text{Lagrangian SAC/PPO}
+
\text{Analytical or Robust Safety Filter}
}
\]

---

## 20. 约束代价定义

### 20.1 视场代价

视场裕度：

\[
m_{\text{FOV}}
=
\min
\{
u-u_{\min},
u_{\max}-u,
v-v_{\min},
v_{\max}-v
\}
\]

代价：

\[
C_{\text{FOV}}
=
[m_{\text{safe}}-m_{\text{FOV}}]_+^2
\]

### 20.2 成像质量代价

\[
C_Q=[Q_{\min}-Q_t]_+^2
\]

### 20.3 像素面积代价

\[
C_A=[A_{\min}-A_{\text{px}}]_+^2
\]

### 20.4 模糊代价

\[
C_B=[B_t-B_{\max}]_+^2
\]

### 20.5 四旋翼物理约束代价

\[
C_z=
[z_{\min}-z_U]_+^2
+
[z_U-z_{\max}]_+^2
\]

\[
C_\Omega=
[\|\Omega_U\|-\Omega_{\max}]_+^2
\]

\[
C_u=
[f-f_{\max}]_+^2
+
[f_{\min}-f]_+^2
+
[\|\tau\|-\tau_{\max}]_+^2
\]

综合代价：

\[
C_{\text{total}}
=
\lambda_FC_{\text{FOV}}
+
\lambda_QC_Q
+
\lambda_AC_A
+
\lambda_BC_B
+
\lambda_zC_z
+
\lambda_\Omega C_\Omega
+
\lambda_uC_u
\]

---

## 21. 参数规格

### 21.1 四旋翼参数

| 参数 | 符号 | 建议初始范围 |
|---|---|---|
| 质量 | \(m\) | 0.8–2.0 kg 或 Flightmare 默认值 |
| 最大速度 | \(v_{\max}\) | 3–8 m/s |
| 最大水平加速度 | \(a_{xy,\max}\) | 2–6 m/s² |
| 最大垂直速度 | \(v_{z,\max}\) | 1–3 m/s |
| 最大角速度 | \(\Omega_{\max}\) | 100–300 deg/s |
| 最小高度 | \(z_{\min}\) | 2–5 m |
| 最大高度 | \(z_{\max}\) | 20–60 m |

### 21.2 相机参数

| 参数 | 符号 | 建议初始范围 |
|---|---|---|
| 图像宽度 | \(W\) | 720 px |
| 图像高度 | \(H\) | 480 px |
| FOV | \(\text{FOV}\) | 70°–90° |
| 安全边界比例 | \(\rho\) | 0.1–0.2 |
| 曝光时间 | \(t_{\text{exp}}\) | 5–20 ms |
| 相机相对位置 | \(p_{CB}\) | 机体中心附近 |
| 相机相对姿态 | \(R_{CB}\) | 朝前 / 斜向下 |

### 21.3 目标运动参数

| 参数 | 符号 | 建议初始范围 |
|---|---|---|
| 目标加速度 | \(a_0\) | 0.5–2.0 m/s² |
| 目标最大速度 | \(v_{T,\max}\) | 1–5 m/s |
| 加速时长 | \(T_{\text{acc}}\) | 2–5 s |
| 匀速时长 | \(T_{\text{const}}\) | 5–15 s |
| 减速时长 | \(T_{\text{dec}}\) | 2–5 s |
| episode 时长 | \(T\) | 20–40 s |

### 21.4 成像约束参数

| 参数 | 符号 | 建议设定 |
|---|---|---|
| 最小像素面积 | \(A_{\min}\) | 初始面积的 30%–60% |
| 最小成像质量 | \(Q_{\min}\) | 归一化质量函数阈值 |
| 最大模糊 | \(B_{\max}\) | 按曝光时间与像素速度设定 |
| 最大观测夹角 | \(\alpha_{\max}\) | 按目标外观可接受角度设定 |
| 最大违规概率 | \(\delta\) | 用于概率安全评价 |

---

## 22. 训练与实验阶段

### Stage 1：Flightmare 固定相机与投影验证

目标：

\[
p_U,R_U,p_T
\rightarrow
(u,v)
\]

验证几何投影与渲染结果一致。

### Stage 2：SO(3) 内层控制器验证

目标：

\[
[p_U^d,v_U^d,R_U^d]
\rightarrow
[p_U,v_U,R_U]
\]

确认内层控制无发散。

### Stage 3：Baseline A/B/C

完成位置跟踪、视觉伺服和规则策略，建立基线结果。

### Stage 4：Method D

训练 reward-only SAC/PPO，观察是否存在低频违规。

### Stage 5：Method E

训练 Lagrangian RL，分析约束学习是否降低违规率。

### Stage 6：Method F2/F3

实现 analytical shield 和 robust shield，对比 D/E/F2/F3。

### Stage 7：F1 oracle upper bound

作为上界参考，分析 F1 与 F2/F3 的 gap。

### Stage 8：消融与鲁棒性

完成姿态耦合、高度调节、质量约束、图像运动约束、安全过滤器、oracle 差异、检测噪声等消融实验。

---

## 23. 消融实验

| 编号 | 消融内容 | 对应假设 |
|---|---|---|
| Ablation 1 | 去除姿态—成像耦合 | H1 |
| Ablation 2 | 去除高度调节 | H2 |
| Ablation 3 | 去除成像质量约束 | H3 |
| Ablation 4 | 去除图像运动约束 | H4 |
| Ablation 5 | 去除安全过滤器 | H5 |
| Ablation 6 | 使用 F1 替代 F2 | oracle 影响分析 |
| Ablation 7 | 加入检测噪声与延迟 | 鲁棒性分析 |

---

## 24. 评价指标

### 24.1 任务成功率

一次 episode 成功，当且仅当：

\[
(u_t,v_t)\in\mathcal{F}_{safe},\quad \forall t
\]

\[
Q_t\geq Q_{\min},\quad \forall t
\]

\[
B_t\leq B_{\max},\quad \forall t
\]

\[
A_{\text{px},t}\geq A_{\min},\quad \forall t
\]

\[
x_U(t)\in\mathcal{X}_{quad},\quad \forall t
\]

任务成功率：

\[
R_{\text{success}}
=
\frac{
N_{\text{successful episodes}}
}{
N_{\text{test episodes}}
}
\]

### 24.2 违规率

\[
P_{\text{FOV-viol}}
=
\frac{
N_{\text{episodes with FOV violation}}
}{
N_{\text{test episodes}}
}
\]

\[
P_{Q-viol}
=
\frac{
N_{\text{episodes with }Q_t<Q_{\min}}
}{
N_{\text{test episodes}}
}
\]

\[
P_{B-viol}
=
\frac{
N_{\text{episodes with }B_t>B_{\max}}
}{
N_{\text{test episodes}}
}
\]

### 24.3 图像稳定性

\[
E_{\text{img,avg}}
=
\frac{1}{T}\sum_t\|e_{\text{img},t}\|
\]

\[
E_{\text{img,max}}
=
\max_t\|e_{\text{img},t}\|
\]

\[
V_{\text{img,max}}
=
\max_t\sqrt{\dot u_t^2+\dot v_t^2}
\]

### 24.4 成像质量

\[
Q_{\min}^{episode}
=
\min_t Q_t
\]

\[
A_{\text{px,min}}
=
\min_t A_{\text{px},t}
\]

\[
B_{\max}^{episode}
=
\max_t B_t
\]

### 24.5 四旋翼动力学

\[
\theta_{\max}^{episode}
=
\max_t|\theta_t|
\]

\[
\phi_{\max}^{episode}
=
\max_t|\phi_t|
\]

\[
\Omega_{\max}^{episode}
=
\max_t\|\Omega_U(t)\|
\]

\[
E_u=
\int_0^T\|u_t\|^2dt
\]

---

## 25. 结果图设计

| 图编号 | 内容 | 目的 |
|---|---|---|
| Fig. 1 | 目标运动阶段 \(a_T,v_T,\sigma_T\) | 展示任务动态 |
| Fig. 2 | UAV 与目标三维轨迹 | 比较空间行为 |
| Fig. 3 | 图像平面轨迹 \((u,v)\) 与安全框 | 检查视场安全 |
| Fig. 4 | 高度—像素面积—视场裕度 | 验证高度权衡 |
| Fig. 5 | 姿态角—图像速度 | 验证姿态—成像耦合 |
| Fig. 6 | 成像质量曲线 | 检查 \(Q_t\geq Q_{\min}\) |
| Fig. 7 | D/E/F2/F3 违规率对比 | 验证约束策略 |
| Fig. 8 | F1/F2/F3 gap 分析 | 分析 oracle 与非 oracle 差异 |
| Fig. 9 | 消融实验结果 | 验证各模块贡献 |
| Fig. 10 | 检测噪声鲁棒性 | 验证 Level 1 |

---

## 26. 实验统计规格

每个实验组应至少记录：

\[
\mu \pm \sigma
\]

或置信区间。

建议统计维度：

1. 多个随机种子；
2. 多个目标运动场景；
3. 多个初始姿态与高度；
4. 多个目标速度与加速度；
5. 多个检测噪声级别。

建议报告：

\[
R_{\text{success}}
\]

\[
P_{\text{viol}}
\]

\[
E_{\text{img,avg}}
\]

\[
V_{\text{img,max}}
\]

\[
Q_{\min}^{episode}
\]

\[
A_{\text{px,min}}
\]

并给出均值、标准差和最坏场景表现。

---

## 27. 六个月推进路线

### Month 1：Flightmare 固定相机与几何投影闭环

任务：

1. 安装并验证 Flightmare 环境；
2. 配置固定相机相对位姿；
3. 构建目标几何投影；
4. 验证 \((u,v)\) 与渲染标注一致；
5. 建立基础日志结构。

产出：

\[
\text{Projection validation report}
\]

### Month 2：SO(3) 控制器与 Baseline A/B/C

任务：

1. 接入或实现 SO(3) 几何控制器；
2. 完成位置跟踪；
3. 完成视觉伺服；
4. 完成质量感知规则策略；
5. 建立对照基线。

产出：

\[
\text{Baseline results}
\]

### Month 3：结构化观测 + Reward-only RL

任务：

1. 构造结构化观测；
2. 训练 SAC/PPO；
3. 完成 Method D；
4. 开始 Ablation 1/2。

产出：

\[
\text{Reward-only RL baseline}
\]

### Month 4：Lagrangian RL

任务：

1. 定义约束代价；
2. 训练 Method E；
3. 对比 Method D；
4. 开始 Ablation 3/4。

产出：

\[
\text{Constrained RL results}
\]

### Month 5：Safety Filter 与 F1/F2/F3 对比

任务：

1. 实现 F2 analytical shield；
2. 实现 F3 robust shield；
3. 设置 F1 oracle upper bound；
4. 完成 D/E/F1/F2/F3 对比；
5. 完成 Ablation 5/6。

产出：

\[
\text{Safety filtering comparison}
\]

### Month 6：鲁棒性、消融补全与论文整理

任务：

1. 完成 Ablation 7；
2. 完成检测噪声与延迟测试；
3. 完成多 seed 统计；
4. 整理 Fig. 1–10；
5. 形成论文或开题材料。

产出：

\[
\text{Simulation study draft}
\]

---

## 28. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| Flightmare 接口适配困难 | 延误实验建设 | 先验证固定相机和投影闭环 |
| SO(3) 控制器接入复杂 | 外层动作无法稳定执行 | 先完成单目标位置跟踪测试 |
| Reward-only RL 奖励投机 | 策略通过拉高规避 FOV | 加入 \(A_{\min}\) 和 \(Q_{\min}\) |
| Lagrangian 约束不稳定 | 违规率震荡 | 调整 \(\lambda\) 学习率与阈值 |
| Safety filter 过于保守 | 任务完成率下降 | 比较 F2/F3 与 F1 gap |
| Level 0 过于理想 | 缺乏感知鲁棒性 | 加入 Level 1 噪声、延迟、丢帧 |
| 消融实验量大 | 时间不足 | 与主实验并行推进 |

---

## 29. 最终理论贡献

### 29.1 固定相机四旋翼视觉保持建模

将无云台固定相机条件下的 UAV tracking 问题转化为姿态—成像耦合下的视觉保持问题。

### 29.2 姿态—成像敏感性分析

通过：

\[
\delta y
\approx
-
J_{\text{proj}}(p_C)
R_{CB}^{T}
\hat{\delta\theta}
R_U^Tr
\]

显式说明机体姿态扰动如何影响图像平面目标位置。

### 29.3 高度—视场—分辨率权衡

高度升高增加视场裕度，但降低目标像素尺度：

\[
z_U\uparrow
\Rightarrow
m_{\text{FOV}}\uparrow
\]

\[
z_U\uparrow
\Rightarrow
A_{\text{px}}\downarrow
\]

### 29.4 安全强化学习视觉保持框架

将视场、成像质量、像素面积、图像运动和四旋翼物理约束纳入 RL 决策框架。

### 29.5 F1/F2/F3 公平安全过滤体系

将 oracle simulator shield 与 analytical / robust safety filter 明确区分，避免 Method F 使用仿真器真模型导致不公平比较。

### 29.6 Flightmare 仿真实验体系

形成基于 Flightmare 的完整仿真实验方案，包括平台、观测、动作、控制器、算法、约束、指标、消融和结果图设计。

---

## 30. 最终结论

本文最终确定的研究方案为：

\[
\boxed{
\text{Flightmare 主平台}
+
\text{固定机体系相机}
+
\text{结构化观测}
+
\text{外层视觉保持 RL}
+
\text{SO(3) 几何内层控制器}
+
\text{Lagrangian 约束学习}
+
\text{Analytical / Robust Safety Filter}
}
\]

该方案在当前定位下具有方法论自洽性：

1. 研究对象明确：固定相机四旋翼，而非云台无人机；
2. 核心问题明确：姿态—成像耦合，而非普通位置跟踪；
3. 仿真平台明确：Flightmare；
4. 策略层级明确：外层视觉保持 RL + 内层几何控制；
5. 观测路线明确：Level 0 → Level 1 → Level 2；
6. 安全方法明确：D/E/F1/F2/F3 分层；
7. 公平性边界明确：F1 是 oracle 上界，F2/F3 是正式主方法；
8. 评价体系明确：视场、质量、模糊、像素尺度、动力学与成功率；
9. 消融实验明确：姿态、高度、质量、图像运动、安全过滤与感知噪声；
10. 推进路线明确：从投影验证到控制器，再到 RL、safety filter、消融和论文整理。

因此，该方案可以作为后续 Flightmare 仿真实验建设、开题报告研究方法部分，以及论文实验设计章节的最终理论依据。
