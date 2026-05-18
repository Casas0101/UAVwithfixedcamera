# 固定相机四旋翼视觉保持与成像质量约束强化学习——代码模块生成方案 v2

> **v2 设计原则**: 前中期以 Python 为核心闭环，仿真器 (Flightmare) 后置为验证平台  
> **基于**: `code_module_generation_plan.md` v1 + Flightmare 后置策略  
> **v1 对照**: v1 中 M1 (Flightmare) 于 Batch 4 进入；v2 中 M1 后移至 Batch 9

---

## 1. v2 设计原则

### 1.1 核心思路

```
原路线 (v1):
  Flightmare → 固定相机 → 控制器 → RL → Safety Filter

v2 路线:
  Python几何/动力学闭环 → 结构化RL → Safety Filter → Flightmare接入验证
```

前中期不处理：
- Flightmare 安装与编译
- Unity 渲染与 RGBCamera
- Docker / WSL / Ubuntu 环境
- C++/Python 桥接

前中期重点完成：
- 目标运动生成、Python 四旋翼简化动力学
- 固定相机几何投影、成像质量评价
- Level 0 / Level 1 观测、reward / constraint
- SAC / Lagrangian SAC、F2/F3 safety filter
- baselines 和 ablation、论文核心曲线

### 1.2 不变的核心模型

虽然推迟 Flightmare，核心公式不变：

```
p_T^C = R_CB^T · R_U^T · (p_T - p_U) + p_CB
(u, v) = h_img(p_U, R_U, p_T)
Q_t ≥ Q_min,  B_t ≤ B_max,  A_px ≥ A_min
```

研究主线：`姿态-成像耦合 + 高度-视场-分辨率权衡 + 安全约束 RL`

### 1.3 M1a → M1 迁移策略

```
M1a (PythonMockQuadEnv):  前中期主环境，使用 Python 动力学积分
M1  (FixedCameraQuadEnv): 后期替换，接入 Flightmare

接口统一: 两者均实现 gym-style reset() / step()
迁移代价: O(1) — 替换一行环境实例化代码
```

---

## 2. 模块层级总览 (与 v1 相同，仅新增 M1a)

```
Layer 0: 环境基础设施
  ├── M0: 项目结构与配置
  ├── M1a: Python Mock 四旋翼环境 (v2 新增)
  ├── M1:  Flightmare 环境封装 (后置)
  └── M2: 目标运动生成器

Layer 1: 感知与评价
  ├── M3: 固定相机几何投影
  ├── M4: 成像质量评价器
  └── M5: 观测构造器 (Level 0 / 1 / 2)

Layer 2: 控制执行
  ├── M6: SO(3) 几何内层控制器
  └── M7: Baseline 控制器 (A / B / C)

Layer 3: 强化学习核心
  ├── M8: 奖励函数与约束代价
  ├── M9: RL 策略网络
  ├── M10: SAC/PPO 训练器 (Method D)
  ├── M11: Lagrangian RL 训练器 (Method E)
  ├── M12a: Safety Filter — F2/F3 (解析/鲁棒安全过滤)
  └── M12b: Safety Filter — F1 (Oracle shield, 后期)

Layer 4: 实验与评价
  ├── M13: 日志与指标记录
  ├── M14: 实验编排与运行器
  └── M15: 结果可视化与图表生成
```

---

## 3. 新增模块详细规格: M1a (Python Mock Quadrotor Environment)

**所属层级**: Layer 0

**职责**: 用纯 Python 实现四旋翼简化动力学环境，替代 Flightmare 作为前中期主环境。提供与 M1 (Flightmare) 完全一致的 gym-style 接口，确保后期迁移零开销。

**为什么需要 M1a**:
- 解除 Flightmare 安装/编译/渲染对前期研究的阻碍
- 加速 M3-M15 全部模块的集成测试和迭代
- 保证接口与 M1 完全对齐，使后期替换为单行代码改动

**文件清单**:
```
env/
├── mock_quad_env.py          # Python 四旋翼动力学环境
├── quadrotor_dynamics.py     # 简化四旋翼动力学积分器
└── __init__.py
```

**关键接口**:

```python
@dataclass
class QuadrotorState:
    """与 M1 中定义完全一致"""
    p_U: np.ndarray     # 位置 (3,)
    v_U: np.ndarray     # 速度 (3,)
    R_U: np.ndarray     # 姿态 SO(3) (3,3)
    Omega_U: np.ndarray # 角速度 (3,)

@dataclass
class TargetState:
    """与 M1 中定义完全一致"""
    p_T: np.ndarray     # 目标位置 (3,)
    v_T: np.ndarray     # 目标速度 (3,)
    a_T: np.ndarray     # 目标加速度 (3,)
    sigma_T: str        # 运动阶段

@dataclass
class EnvState:
    """与 M1 中定义完全一致"""
    quadrotor: QuadrotorState
    target: TargetState
    time: float
    f: float
    tau: np.ndarray


class QuadrotorDynamics:
    """简化四旋翼动力学积分器 (Forward Euler / RK4)

    状态: [p_U, v_U, R_U, Omega_U]
    控制: [f, tau]  (来自内层几何控制器)

    动力学方程:
      p_dot = v
      v_dot = g·e3 - (f/m) · R·e3
      R_dot = R · hat(Omega)
      Omega_dot = J⁻¹ · (tau - Omega × J·Omega)
    """

    def __init__(self, config: QuadrotorConfig, dt: float,
                 integration: str = 'rk4'):
        self.m = config.m
        self.J = np.array(config.J)
        self.g = 9.81
        self.dt = dt
        self.integration = integration  # 'euler' | 'rk4'

    def step(self, state: QuadrotorState,
             f: float, tau: np.ndarray) -> QuadrotorState:
        """前向积分一步，返回新状态"""

    def _euler_step(self, state, f, tau) -> QuadrotorState: ...
    def _rk4_step(self, state, f, tau) -> QuadrotorState: ...


class PythonMockQuadEnv(gym.Env):
    """Gym-style Python 环境

    Action space: [vx_d, vy_d, vz_d, psi_dot_d] (4,)   -- 与 M1 一致
    Observation space: 由 M5 ObservationBuilder 决定

    内部闭环:
      1. action → M6 SO3GeometricController → [f, tau]
      2. QuadrotorDynamics.step() → 新四旋翼状态
      3. M2 TargetMotionGenerator.get_state(t+dt) → 新目标状态
      4. M3 FixedCameraProjection.project() → (u, v, Z_C)
      5. M4 ImagingQualityEvaluator.evaluate() → Q_t
      6. M5 ObservationBuilder.build() → obs
      7. M8 RewardFunction.compute() → reward
      8. M8 ConstraintCosts.compute_all() → costs
    """

    def __init__(self, config: Config):
        self.cfg = config
        self.dt = 0.02  # 50Hz, 与计划一致

        # 子模块 (全部为 Python 实现)
        self.target_generator: TargetMotionGenerator | None = None
        self.inner_ctrl = SO3GeometricController(config.quadrotor)
        self.dynamics = QuadrotorDynamics(config.quadrotor, self.dt)
        self.camera = FixedCameraProjection(
            CameraIntrinsics.from_config(config.camera),
            CameraExtrinsics.from_config(config.camera)
        )
        self.quality = ImagingQualityEvaluator(...)
        self.obs_builder: ObservationBuilder  # 由外部注入
        self.reward_fn = RewardFunction(config)
        self.cost_fn = ConstraintCosts(config.constraint)

        # 内部状态
        self._quadrotor_state: QuadrotorState
        self._target_state: TargetState
        self._step_count: int

        self.action_space = spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32)
        # obs_space 在 set_obs_builder 后设定

    def set_obs_builder(self, builder: ObservationBuilder):
        """注入观测构造器"""
        self.obs_builder = builder
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(builder.obs_dim,), dtype=np.float32
        )

    def reset(self, seed: int | None = None,
              options: dict | None = None) -> tuple[np.ndarray, dict]:
        """重置环境:
        1. 初始化四旋翼状态到指定起始位置/姿态
        2. 随机选择或指定目标运动参数
        3. 重置 target_generator
        4. 重置 inner_ctrl 内部期望状态
        5. 返回初始 obs
        """

    def step(self, action: np.ndarray
             ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """执行一步:
        1. action 反归一化 → [vx_d, vy_d, vz_d, psi_dot_d]
        2. 更新 inner_ctrl 期望状态
        3. inner_ctrl.compute_control() → [f, tau]
        4. dynamics.step() → 新 QuadrotorState
        5. target_generator.get_state() → 新 TargetState
        6. camera.project() → (u, v, Z_C, in_fov)
        7. quality.evaluate() → Q_t, B_t, A_px
        8. obs_builder.build() → obs
        9. reward_fn.compute() → r_t
        10. cost_fn.compute_all() → C_t
        11. 检测终止/截断条件
        返回: (obs, reward, terminated, truncated, info)
        """

    # --- 以下方法与 M1 FixedCameraQuadEnv 保持一致，但返回 None ---
    def get_rgb_image(self) -> None:
        """M1a 不渲染 RGB，返回 None。Level 2 观测需 M1 支持"""
        return None

    def get_depth_image(self) -> None:
        return None

    def get_segmentation(self) -> None:
        return None

    # --- M1a 独有方法 ---
    def get_ground_truth_state(self) -> EnvState:
        """返回真实环境状态 (M1a 中即为当前内部状态)"""
        return EnvState(
            quadrotor=self._quadrotor_state,
            target=self._target_state,
            time=self._step_count * self.dt,
            f=self._last_f,
            tau=self._last_tau,
        )
```

**与 M1 (Flightmare) 的接口对比**:

| 方法 | M1a (PythonMockQuadEnv) | M1 (FixedCameraQuadEnv) |
|------|------------------------|------------------------|
| `reset()` | Python 初始化 | Flightmare 重置 |
| `step(action)` | Python 动力学积分 | Flightmare 仿真步进 |
| `get_rgb_image()` | 返回 None | 返回 RGB ndarray |
| `get_ground_truth_state()` | 返回内部状态 | 返回 Flightmare 真值 |
| `action_space` | Box(4,) | Box(4,) |
| `observation_space` | 由 obs_builder 决定 | 由 obs_builder 决定 |

**依赖**: M0, M2, M3, M4, M5, M6, M8

---

## 4. v2 依赖关系图

```
M0 (config)
 │
 ├── M2 (target) ──────────────────────┐
 ├── M3 (projection) ─────────────────┤
 │    │                                │
 │    ├── M4 (quality) ───────────────┤
 │    │    │                           │
 │    │    └── M5 (obs) ──────────────┤
 │    │                                │
 │    └── M6 (geo ctrl) ──────────────┤
 │         │                           │
 │         └── M7 (baselines) ────────┤
 │                                      │
 ├── M8 (reward/cost) ────────────────┤
 │    │                                │
 │    └── M9 (networks) ──────────────┤
 │         │                           │
 │         ├── M10 (sac) ─────────────┤
 │         │    │                      │
 │         │    └── M11 (lagrangian) ─┤
 │         │                           │
 │         └──────────────────────────┤
 │                                      │
 ├── M1a (Python mock env) ───────────┤
 │    │  (接入全部 Layer 1/2/3 模块)    │
 │    │                                │
 │    ├── M12a (F2/F3 safety filter) ─┤
 │    │                                │
 │    ├── M14 (experiment runner) ────┤
 │    │    │                           │
 │    │    └── M15 (viz) ─────────────┤
 │    │                                │
 │    └── M13 (logger) ───────────────┤
 │                                      │
 └── M1 (Flightmare env) ─────────────┤  ← 后期接入
      │                                │
      ├── M12b (F1 oracle shield) ────┤
      │                                │
      └── M5-Level2 (image obs) ──────┘
```

---

## 5. v2 生成顺序与工作量估算

| 批次 | 模块 | 预估工作量 | 依赖 | 阶段目标 |
|------|------|-----------|------|---------|
| **Batch 0** | M0 | 0.5天 | 无 | 项目骨架、YAML 配置 |
| **Batch 1** | M2, M3, M6 | 1.5天 | M0 | 目标运动 + 相机投影 + SO(3) 控制器 |
| **Batch 2** | M4, M5, M8, M13 | 2天 | M0, M3 | 成像质量 + 观测 + reward/cost + 日志 |
| **Batch 3** | M1a | 1.5天 | M0, M2, M3, M4, M5, M6, M8 | Python 闭环环境 |
| **Batch 4** | M7 | 0.5天 | M3, M5, M6 | Baseline A/B/C |
| **Batch 5** | M9, M10 | 2天 | M5, M8, M0 | SAC 网络 + reward-only RL |
| **Batch 6** | M11 | 1天 | M10, M9, M8 | Lagrangian RL |
| **Batch 7** | M12a, M14 | 2.5天 | M1a, M3, M4, M6, M8, M10, M11 | F2/F3 safety filter + 实验编排 |
| **Batch 8** | M15 | 1.5天 | M13, M14 | 全部图表生成 |
| **Batch 9** | M1 | 2天 | M0 | Flightmare 环境接入 |
| **Batch 10** | M12b | 0.5天 | M1, M12a | F1 oracle shield 上界 |
| **Batch 11** | M5-Level2 | 1天 | M1 | 图像观测扩展 |

**总计: 约 16.5 个工作日** (比 v1 多 3 天，因新增 M1a + 拆分 M12)

### 各批次的阶段产出

| 批次范围 | 阶段 | 可产出 |
|----------|------|--------|
| Batch 0-2 | 前期：几何与评价闭环 | Fig 1 目标运动；Fig 3 图像平面轨迹；Fig 4 高度-面积-视场裕度；Fig 5 姿态-图像速度 |
| Batch 3-4 | 前期：Python 闭环与 baseline | Baseline A/B/C 初步对比表；姿态角-图像速度相关性验证 |
| Batch 5-7 | 中期：RL 与 Safety Filter | Method D/E/F2/F3 违规率对比；Ablation 1-5 |
| Batch 8 | 中期：图表生成 | 全部 Fig 1-10 及训练曲线 |
| Batch 9-11 | 后期：仿真验证 | Flightmare 渲染一致性验证；F1 oracle 上界；Level 2 拓展 |

---

## 6. M1a → M1 迁移指南

### 6.1 接口一致性保证

M1a 和 M1 必须共享以下接口签名：

```python
# 环境基类 (或 Protocol)
class QuadEnvProtocol(Protocol):
    action_space: gym.Space
    observation_space: gym.Space

    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]: ...
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]: ...
    def get_rgb_image(self) -> np.ndarray | None: ...
    def get_ground_truth_state(self) -> EnvState: ...
```

### 6.2 替换步骤

```python
# 前中期 (Batch 3-8)
env = PythonMockQuadEnv(config)
env.set_obs_builder(Level0Builder(config))

# 后期 (Batch 9+)
# env = FixedCameraQuadEnv(config)   # 仅替换此行
# 其余 RL/safety filter/logger/experiment_runner 代码不变
```

### 6.3 关键参数对齐

| 参数 | M1a | M1 | 对齐方式 |
|------|-----|-----|---------|
| `dt` | 0.02 | 0.02 | 硬编码一致 |
| `action_space` | Box(4,) [-1,1] | Box(4,) [-1,1] | 接口一致 |
| 状态定义 | `QuadrotorState` | `QuadrotorState` | 同一 dataclass |
| 目标运动 | M2 `TargetMotionGenerator` | M2 `TargetMotionGenerator` | 复用同一模块 |
| 相机投影 | M3 `FixedCameraProjection` | M3 `FixedCameraProjection` | 复用同一模块 |
| 质量评价 | M4 `ImagingQualityEvaluator` | M4 `ImagingQualityEvaluator` | 复用同一模块 |
| 观测构造 | M5 `ObservationBuilder` | M5 `ObservationBuilder` | 复用同一模块 |
| 奖励/约束 | M8 | M8 | 复用同一模块 |
| RGB 图像 | `None` | `ndarray (H,W,3)` | M1a 返回 None，调用方需判空 |

### 6.4 已知差异与处理

| 差异项 | M1a 行为 | M1 行为 | 对 RL 的影响 |
|--------|---------|---------|-------------|
| 动力学精度 | RK4 积分，无气动/柔性效应 | Flightmare 物理引擎 | Level 0/1 观测不依赖动力学精度差异，safety filter 的 predictor 需在 M1 上重校准 |
| 碰撞检测 | 高度下限 + 速度上限 | Flightmare 碰撞引擎 | 前中期用简化约束 (C_z, C_Omega) 替代 |
| 传感器噪声 | 无 (真值直出) | Flightmare 噪声模型 | Level 1 观测在 M5 中显式添加噪声，不依赖环境 |
| RGB 渲染 | 无 | Unity 渲染 | 仅影响 Level 2 观测，前中期不涉及 |

---

## 7. M12 拆分说明

### 7.1 v1 → v2 变化

```
v1: M12 (Safety Filter 模块)  包含 F1, F2, F3  -- 依赖 M1 (Flightmare)

v2: M12a (Safety Filter — F2/F3)  -- 仅依赖 M1a, M3, M4, M6, M8
    M12b (Safety Filter — F1)     -- 依赖 M1 (Flightmare) + M12a 基类
```

### 7.2 M12a 文件清单

```
rl/
├── safety_filter/
│   ├── __init__.py
│   ├── safety_filter_base.py     # 基类 SafetyFilter
│   ├── analytical_shield.py      # F2: 解析模型一步预测
│   ├── robust_shield.py          # F3: 鲁棒安全过滤
│   ├── predictor.py              # 解析预测模型 f_ana
│   └── shield_optimizer.py       # 约束优化求解器
```

### 7.3 M12b 文件清单 (后期)

```
rl/
├── safety_filter/
│   └── oracle_shield.py          # F1: Oracle (Flightmare 真动力学)
```

---

## 8. v2 阶段性目标总结

### 前期目标 (Batch 0-4)
> 用 Python 验证几何、质量、约束和 baseline

产出：
- Fig. 1 目标运动曲线
- Fig. 3 图像平面轨迹 + 安全框
- Fig. 4 高度—面积—视场裕度三子图
- Fig. 5 姿态—图像速度双子图
- Baseline A/B/C 初步违规率对比

### 中期目标 (Batch 5-8)
> 用 Python 跑通 D/E/F2/F3 并生成全部图表

产出：
- Method D (Reward-only RL) 训练曲线与评估
- Method E (Lagrangian RL) 约束满意度
- F2 (Analytical Shield) 违规率降低验证
- F3 (Robust Shield) 鲁棒性验证
- Ablation 1-5 消融实验对比
- Method D/E/F2/F3 对比表 (P_FOV, P_Q, P_B, R_success)
- 全部 Fig 1-10 论文级图表

### 后期目标 (Batch 9-11)
> 接入 Flightmare 验证仿真一致性

产出：
- fixed camera in Flightmare 几何投影与渲染一致性
- F1 oracle shield 上界
- Flightmare 中复现实验
- Level 2 图像观测扩展

---

## 9. 使用建议

1. **生成顺序**: 严格按 Batch 0 → 1 → ... → 11，低层模块先生成
2. **配置先行**: M0 的 YAML 文件是所有模块的参数来源，于 Batch 0 锁死 `config/base.yaml`
3. **日志格式锁定**: M13 在 Batch 2 即确定日志 schema，避免后续 M15 重写
4. **环境替换时机**: Batch 3-8 使用 M1a；Batch 9 起通过一行代码切换为 M1
5. **测试策略**: 每批次完成后写集成测试 (如 `tests/test_batchN_integration.py`)
6. **Git 策略**: 每完成一个 Batch 提交一次，保持可回滚
7. **M1a → M1 迁移**: 在 Batch 7-8 完成后、实验结果稳定后，再接入 M1。若 Python 环境结果已足够，可考虑将 Batch 9-11 作为独立阶段
