import time
import os
from pathlib import Path

import mujoco.viewer
import mujoco
import torch
import yaml
from slider_pos_controller import SliderPosController
import numpy as np  # <--- 新增导入

# ======================================================================
# 新增：全局预计算区 (用于 mj_multiRay 的极速 Height Scan)
# ======================================================================
# 1. 定义地面上 17x11 的目标网格点 (局部坐标系)
_xs = np.linspace(-0.8, 0.8, 17)
_ys = np.linspace(-0.5, 0.5, 11)
# _grid_x, _grid_y = np.meshgrid(_xs, _ys, indexing='ij')
_grid_x, _grid_y = np.meshgrid(_xs, _ys, indexing='xy')

# 地面网格目标点 (注意 x 方向有 0.2 的 offset，z 为 0)
_TARGET_PTS_LOCAL = np.stack([_grid_x.flatten() + 0.2, _grid_y.flatten(), np.zeros(187)], axis=1)

# 2. 传感器起点 (相对于基座的 Yaw 投影，高度在 3.0 米处)
_SENSOR_POS_LOCAL = np.array([0.2, 0.0, 3.0], dtype=np.float64)

# 3. 计算从传感器发向地面网格的方向向量，并严格【归一化】
_vec_local = _TARGET_PTS_LOCAL - _SENSOR_POS_LOCAL
_norms = np.linalg.norm(_vec_local, axis=1, keepdims=True)
_VEC_LOCAL_NORM = (_vec_local / _norms).astype(np.float64) # 形状: (187, 3)

# 4. 预分配底层 C-API 需要的输出内存
_DIST_OUT = np.zeros(187, dtype=np.float64)
_GEOMID_OUT = np.zeros(187, dtype=np.int32)

# 5. 可视化击中点的球体颜色 (不透明红色)
_HIT_RGBA = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)

_GEOM_GROUP = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
# ======================================================================

current_file = Path(__file__)
LEGGED_GYM_ROOT_DIR = str(current_file.parent.parent.parent)
print("LEGGED_GYM_ROOT_DIR",LEGGED_GYM_ROOT_DIR)

class CommandInterpolator:
    """复刻 IsaacLab 轨迹插值逻辑，并根据目标点自动计算朝向姿态"""
    def __init__(self, dt: float, target_speed: float = 0.3):
        self.dt = dt
        self.target_speed = target_speed
        
        self.start_pos = None
        self.goal_pos = None
        self.goal_quat = None
        
        self.current_step = 0
        self.total_steps = 0
        self.is_active = False
        
        # 🌟 新增：启动状态与悬停锁定坐标
        self.initialized = False
        self.hold_pos = None   
        self.hold_quat = None  

    def update_and_step(self, current_ee_pos: torch.Tensor, target_pos: torch.Tensor):
        # ==========================================
        # 1. 启动时的静默初始化 (极其重要)
        # ==========================================
        if not self.initialized:
            # 第一帧时，死死锁定机器人的当前真实物理位置作为悬停目标
            self.hold_pos = current_ee_pos.clone()
            self.hold_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
            
            # 悄悄记录下键盘传过来的初始默认值，但不触发任何插值运动
            self.goal_pos = target_pos.clone() 
            self.initialized = True
            
            return self.hold_pos, self.hold_quat

        # ==========================================
        # 2. 检查终端是否输入了新的指令
        # ==========================================
        if torch.norm(self.goal_pos - target_pos) > 0.01:
            # 收到新指令，将当前位置设为起点，终端输入设为终点
            self.start_pos = current_ee_pos.clone()
            self.goal_pos = target_pos.clone()
            
            # 自动计算指向目标的姿态
            direction = self.goal_pos - self.start_pos
            direction_norm = torch.norm(direction).clamp(min=1e-6)
            dir_unit = direction / direction_norm

            yaw = torch.atan2(dir_unit[1], dir_unit[0])
            xy_norm = torch.norm(dir_unit[:2])
            pitch = torch.atan2(dir_unit[2], xy_norm)
            roll = torch.zeros_like(yaw) # 默认不发生滚转

            self.goal_quat = euler_xyz_to_quat_wxyz(roll, pitch, yaw)
            
            # 计算平滑移动所需的步数
            distance = direction_norm.item()
            if distance < 1e-4:
                self.total_steps = 1
            else:
                duration = distance / self.target_speed
                self.total_steps = max(1, int(duration / self.dt))
            
            self.current_step = 0
            self.is_active = True

        # ==========================================
        # 3. 输出插值路点或维持悬停
        # ==========================================
        if self.is_active:
            # 步数推进
            self.current_step = min(self.current_step + 1, self.total_steps)
            alpha = float(self.current_step) / float(self.total_steps)
            
            # 位置平滑插值，姿态直接锁定目标朝向
            interp_pos = self.start_pos + alpha * (self.goal_pos - self.start_pos)
            interp_quat = self.goal_quat
            
            # 实时更新悬停坐标为当前路点（防止运动结束后掉落）
            self.hold_pos = interp_pos.clone()
            self.hold_quat = interp_quat.clone()
            
            return interp_pos, interp_quat
        else:
            # 如果终端没有输入任何新指令，死死锁住悬停坐标，向策略输出固定目标
            return self.hold_pos, self.hold_quat

def get_gravity_orientation(quaternion):
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    gravity_orientation = torch.zeros(3)

    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)

    return gravity_orientation

def get_yaw_rot_mat_np(quat):
    """提取纯 Yaw 角旋转矩阵 (NumPy 版本)"""
    qw, qx, qy, qz = quat[0], quat[1], quat[2], quat[3]
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy**2 + qz**2))
    cos_y = np.cos(yaw)
    sin_y = np.sin(yaw)
    return np.array([
        [cos_y, -sin_y, 0],
        [sin_y,  cos_y, 0],
        [    0,      0, 1]
    ], dtype=np.float64)

def euler_xyz_to_quat_wxyz(roll, pitch, yaw):
    """
    将欧拉角 (roll, pitch, yaw) 转换为四元数 [w, x, y, z]。
    完全等价于 IsaacLab 的 quat_from_euler_xyz 并在内部对齐 MuJoCo 的 wxyz 格式。
    """
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return torch.tensor([w, x, y, z], dtype=torch.float32)

def get_height_scan_multiray(m, d, base_pos, base_quat, viewer=None):
    """使用 mj_multiRay 实现的点光源扩散 Height Scan (支持击中点可视化)"""
    base_pos_np = base_pos.numpy().astype(np.float64)
    quat_np = base_quat.numpy()
    
    rot_mat = get_yaw_rot_mat_np(quat_np)
    sensor_pos_world = base_pos_np + rot_mat @ _SENSOR_POS_LOCAL
    vec_world = _VEC_LOCAL_NORM @ rot_mat.T 
    
    # 开火！计算射线距离
    mujoco.mj_multiRay(
        m, d, 
        sensor_pos_world,         
        vec_world.flatten(),      
        _GEOM_GROUP, 1, -1,              
        _GEOMID_OUT, _DIST_OUT,                
        187, 10.0                      
    )

    valid_hits = _DIST_OUT > 0
    hit_z = np.zeros(187, dtype=np.float64)
    hit_z[valid_hits] = sensor_pos_world[2] + _DIST_OUT[valid_hits] * vec_world[valid_hits, 2]

    # ==========================================
    # 🌟 终极修正：MuJoCo 实时击中点球体可视化逻辑
    # ==========================================
    if viewer is not None:
        # 【关键修复】：加上 viewer.lock()，锁住渲染线程！
        with viewer.lock():
            # 每次绘制前清空上一帧画的旧球体
            viewer.user_scn.ngeom = 0 
            
            # 预先生成一个扁平化的 3x3 单位矩阵
            identity_mat = np.eye(3, dtype=np.float64).flatten()
            
            # 遍历 187 个点，在击中位置画小球
            for i in range(187):
                # 确保不要超过场景允许的最大绘制数量 (默认 maxgeom 通常是 1000)
                if _DIST_OUT[i] > 0 and viewer.user_scn.ngeom < viewer.user_scn.maxgeom:
                    # 计算击中点的绝对物理位置 (x, y, z)
                    hit_pos = sensor_pos_world + _DIST_OUT[i] * vec_world[i]
                    
                    # 设定球体的半径 (0.02 就是 2 厘米)
                    sphere_size = np.array([0.02, 0.0, 0.0], dtype=np.float64)
                    
                    # 获取当前要操作的空几何体位置
                    geom = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                    
                    # 初始化几何体为红色小球
                    mujoco.mjv_initGeom(
                        geom,
                        mujoco.mjtGeom.mjGEOM_SPHERE, 
                        sphere_size, 
                        hit_pos,          
                        identity_mat,     
                        _HIT_RGBA         
                    )
                    
                    # 几何体数量 +1
                    viewer.user_scn.ngeom += 1
    # ==========================================
    
    # 计算最终网络观测值 (Offset 为 0.3)
    scan_heights = sensor_pos_world[2] - hit_z - 0.3 - 3.0 # 3.0是传感器高度，0.3是额外的 offset
    return torch.from_numpy(scan_heights.astype(np.float32))

def get_ee_command_obs(ee_pos, ee_quat, target_pos, target_quat):
    """复刻 IsaacLab: current_ee_pose_in_ee_frame (9维)"""
    w, x, y, z = ee_quat[0], ee_quat[1], ee_quat[2], ee_quat[3]
    ee_rot_mat = torch.tensor([
        [1 - 2*(y**2 + z**2), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),       1 - 2*(x**2 + z**2), 2*(y*z - x*w)],
        [2*(x*z - y*w),       2*(y*z + x*w),       1 - 2*(x**2 + y**2)]
    ], dtype=torch.float32)
    
    pos_rel_env = target_pos - ee_pos
    pos_rel_ee = ee_rot_mat.T @ pos_rel_env
    pos_rel_ee = pos_rel_ee * 10.0  # scale
    
    ee_quat_conj = torch.tensor([w, -x, -y, -z], dtype=torch.float32)
    w1, x1, y1, z1 = ee_quat_conj
    w2, x2, y2, z2 = target_quat
    quat_diff = torch.tensor([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ], dtype=torch.float32)
    
    dw, dx, dy, dz = quat_diff
    rot_mat_diff = torch.tensor([
        [1 - 2*(dy**2 + dz**2), 2*(dx*dy - dz*dw),     2*(dx*dz + dy*dw)],
        [2*(dx*dy + dz*dw),       1 - 2*(dx**2 + dz**2), 2*(dy*dz - dx*dw)],
        [2*(dx*dz - dy*dw),       2*(dy*dz + dx*dw),       1 - 2*(dx**2 + dy**2)]
    ], dtype=torch.float32)
    
    rot_6d = torch.cat([rot_mat_diff[:, 0], rot_mat_diff[:, 1]])
    rot_6d = rot_6d * 1.5  # scale
    
    return torch.cat([pos_rel_ee, rot_6d])

def get_ee_pos_error(ee_pos, ee_quat, target_pos):
    """仅计算末端局部坐标系下的目标位置差 (3维)"""
    w, x, y, z = ee_quat[0], ee_quat[1], ee_quat[2], ee_quat[3]
    
    # 1. 构建当前末端执行器的旋转矩阵
    ee_rot_mat = torch.tensor([
        [1 - 2*(y**2 + z**2), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),       1 - 2*(x**2 + z**2), 2*(y*z - x*w)],
        [2*(x*z - y*w),       2*(y*z + x*w),       1 - 2*(x**2 + y**2)]
    ], dtype=torch.float32)
    
    # 2. 计算世界坐标系下的位置差
    pos_rel_env = target_pos - ee_pos
    
    # 3. 投影到末端局部坐标系 (左乘旋转矩阵的转置)
    pos_rel_ee = ee_rot_mat.T @ pos_rel_env
    
    # 4. 保持你原代码里的缩放比例 (让网络对误差更敏感)
    pos_rel_ee = pos_rel_ee * 0.5 
    
    return pos_rel_ee

def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Calculates torques from position commands"""
    target_q = torch.tensor(target_q)
    q = torch.tensor(q)
    kp = torch.tensor(kp)
    target_dq = torch.tensor(target_dq)
    dq = torch.tensor(dq)
    kd = torch.tensor(kd)
    return (target_q - q) * kp + (target_dq - dq) * kd

if __name__ == "__main__":
    # get config file name from command line
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", type=str, help="config file name in the config folder")
    args = parser.parse_args()
    config_file = args.config_file
    # kb_controller = KeyboardController()
    # 创建滑动条位置控制器，设置合理的工作空间范围
    kb_controller = SliderPosController(
        x_range=(-2.0, 2.0),   # 前后方向
        y_range=(-2.0, 2.0),  # 左右方向
        z_range=(0.1, 0.6)    # 上下方向
    )

    with open(f"{LEGGED_GYM_ROOT_DIR}/deploy/deploy_mujoco/configs/{config_file}", "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        leg_policy_path = config["leg_policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
        arm_policy_path = config["arm_policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)

        xml_path = config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)

        simulation_duration = config["simulation_duration"]
        simulation_dt = config["simulation_dt"]
        control_decimation = config["control_decimation"]

        kps = torch.tensor(config["kps"], dtype=torch.float32)
        kds = torch.tensor(config["kds"], dtype=torch.float32)

        default_angles = torch.tensor(config["default_angles"], dtype=torch.float32)

        num_leg_actions = config["num_leg_actions"]
        num_arm_actions = config["num_arm_actions"]

        num_leg_obs = config["num_leg_obs"]
        num_arm_obs = config["num_arm_obs"]
        num_hist = config["num_hist"]
        num_env = config["num_env"]

        action_scale = torch.tensor(config["action_scale"], dtype=torch.float32)

    # define context variables
    
    leg_action = torch.zeros(num_env,num_leg_actions, dtype=torch.float32)
    arm_action = torch.zeros(num_env,num_arm_actions, dtype=torch.float32)
    target_indices = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]  # 目标顺序
    target_dof_pos = default_angles
    leg_obs = torch.zeros(num_env,num_leg_obs , dtype=torch.float32)
    # leg_obs_hist = torch.zeros(num_env,num_hist*num_leg_obs)

    arm_obs = torch.zeros(num_env,num_arm_obs , dtype=torch.float32)
    # arm_obs_hist = torch.zeros(num_env,num_hist*num_arm_obs)

    counter = 0

    # Load robot model
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt

    #####################
    # dpos 
    # dim = 25 :
    # [0:7]: 基座的位置（x, y, z）和四元数（qw, qx, qy, qz）
    # [7:25]: 关节的位置
    # dvel 
    # dim = 24 :
    # [0:6]: 基座的线速度（3个）和角速度（3个）
    # [6:24]: 关节的速度
    #####################

    # load policy
    leg_policy = torch.jit.load(leg_policy_path)
    arm_policy = torch.jit.load(arm_policy_path)

    # print("leg_policy",leg_policy)
    # print("arm_policy",arm_policy)

    # 获取末端执行器的 Body ID (务必替换为 XML 中的实际名字)
    ee_body_name = "end_effector"  # <---- 改成你 XML 里的机械臂末端名称
    ee_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ee_body_name)
    if ee_body_id == -1:
        raise ValueError(f"Body '{ee_body_name}' not found in the XML model!")
    # 初始化轨迹插值器
    control_dt = simulation_dt * control_decimation
    # 速度设定为 0.5 m/s (这与你 UniformPoseCommand 中采样的 target_speed 0.3~0.8m/s 是对齐的)
    pose_interpolator = CommandInterpolator(dt=control_dt, target_speed=0.3)


    fake_ee_obs = torch.tensor([ 0.1, -0.0101, -0.0519,  0.3890, -0.0107,  1.4486,  0.1216,  1.4949,
        -0.0216])

    with mujoco.viewer.launch_passive(m, d) as viewer:
        # Close the viewer automatically after simulation_duration wall-seconds.
        start = time.time()
        while viewer.is_running() and time.time() - start < simulation_duration:
            step_start = time.time()

            tau = pd_control(target_dof_pos, d.qpos[7:], kps, torch.zeros_like(kds), d.qvel[6:], kds)
            d.ctrl[:] = tau
            # # mj_step can be replaced with code that also evaluates
            # # a policy and applies a control signal before stepping the physics.
            mujoco.mj_step(m, d)

            counter += 1
            if counter % control_decimation == 0:

                cmd = kb_controller.get_pos_command()
                final_target_pos = torch.tensor(cmd['pos'], dtype=torch.float32)

                # create observation
                qj = torch.tensor(d.qpos[7:])
                dqj = torch.tensor(d.qvel[6:])
                quat = torch.tensor(d.qpos[3:7])
                omega = torch.tensor(d.qvel[3:6])
                base_pos = torch.tensor(d.qpos[0:3], dtype=torch.float32)
                ee_pos = torch.tensor(d.xpos[ee_body_id], dtype=torch.float32)
                ee_quat = torch.tensor(d.xquat[ee_body_id], dtype=torch.float32)

                



                qj = (qj - default_angles) 
                dqj = dqj 
                gravity_orientation = get_gravity_orientation(quat)
                omega = omega 
                # 获取地形 height scan
                height_scans = get_height_scan_multiray(m, d, base_pos, quat, viewer)

                obs_pos_commands = get_ee_pos_error(ee_pos, ee_quat, final_target_pos)
            

                # leg obs 
                leg_obs[:,0:3] = omega * 0.25 # ang vel 
                leg_obs[:,3:15] = qj[:12] # joint pos
                leg_obs[:,3:15] = (leg_obs[:,3:15])[:, target_indices]
                leg_obs[:,15:27] = dqj[:12] * 0.05  # joint vel
                leg_obs[:,15:27]  = (leg_obs[:,15:27] )[:, target_indices]
                leg_obs[:,27:39] = leg_action # action
                leg_obs[:,39:42] = gravity_orientation # gravity_orientation 
                leg_obs[:,42:45] = obs_pos_commands      # pos_commands
                # leg_obs[:,42:51] = fake_ee_obs      # pos_commands (测试用死数据，看看网络能不能学会根据这个固定的假命令输出合理的动作)
                # print("obs_pos_commands", obs_pos_commands)
                # leg_obs[:,51:238] = height_scans                     # height scan

                # arm obs 

                # arm_obs[:,0:3] = omega # ang vel 
                # arm_obs[:,3:9] = qj[12:18] # joint pos
                # arm_obs[:,9:15] = dqj[12:18]  # joint vel
                # arm_obs[:,15:21] = arm_action # action
                # arm_obs[:,21:28] = apply_control(control_actions)[:,3:] # command
                # arm_obs[:,28:31] = gravity_orientation # gravity_orientation

                arm_obs[:,0:6] = qj[12:18]
                arm_obs[:,6:12] = dqj[12:18] * 0.05
                arm_obs[:,12:18] = arm_action
                arm_obs[:,18:21] = obs_pos_commands       # pos_commands
                # arm_obs[:,18:27] = fake_ee_obs       # pos_commands (测试用死数据，看看网络能不能学会根据这个固定的假命令输出合理的动作)
                # arm_obs[:,27:214] = height_scans            # height scan

                # leg_obs_hist = (torch.cat((leg_obs, leg_obs_hist),dim=1))[:, :num_hist*num_leg_obs]
                # arm_obs_hist = (torch.cat((arm_obs, arm_obs_hist),dim=1))[:, :num_hist*num_arm_obs]

                leg_action = leg_policy(leg_obs,arm_obs)
                arm_action = arm_policy(arm_obs,leg_obs)
                leg_action_out = leg_action[:, target_indices]
                action_out = torch.cat((leg_action_out, arm_action),dim=1)
                target_dof_pos = action_out * action_scale + default_angles

            viewer.sync()

            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
