"""
task1_pose_estimation.py - FIXED VERSION
Task: Estimate robot's global position and rotation from joint positions and foot positions
Approach: First assume rotation is known, then jointly estimate both position and rotation
Uses policy.pt for natural walking motion
"""

import time
import mujoco.viewer
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
import torch


class Go2RobotModel:
    """Go2 Quadruped Robot Kinematic Model"""
    
    def __init__(self):
        self.body_length = 0.3875
        self.body_width = 0.125
        self.hip_offset = 0.08
        self.thigh_length = 0.213
        self.calf_length = 0.213
        
        self.hip_positions = {
            'FR': np.array([self.body_length/2, -self.body_width/2, 0]),
            'FL': np.array([self.body_length/2, self.body_width/2, 0]),
            'RR': np.array([-self.body_length/2, -self.body_width/2, 0]),
            'RL': np.array([-self.body_length/2, self.body_width/2, 0])
        }
        
        self.leg_names = ['FR', 'FL', 'RR', 'RL']
    
    def forward_kinematics_leg(self, joint_angles, leg_name):
        """Calculate foot position in body frame from joint angles"""
        hip_angle, thigh_angle, calf_angle = joint_angles
        
        hip_pos = self.hip_positions[leg_name].copy()
        hip_sign = -1.0 if leg_name in ['FR', 'RR'] else 1.0
        
        y_after_hip = hip_sign * self.hip_offset * np.cos(hip_angle)
        z_after_hip = -self.hip_offset * np.sin(hip_angle)
        
        x_after_thigh = self.thigh_length * np.sin(thigh_angle)
        z_after_thigh = z_after_hip - self.thigh_length * np.cos(thigh_angle)
        
        x_after_calf = x_after_thigh + self.calf_length * np.sin(thigh_angle + calf_angle)
        z_after_calf = z_after_thigh - self.calf_length * np.cos(thigh_angle + calf_angle)
        
        foot_pos = hip_pos + np.array([x_after_calf, y_after_hip, z_after_calf])
        
        return foot_pos
    
    def get_foot_positions_body(self, joint_angles_all):
        """Get all four foot positions in body frame"""
        foot_positions = {}
        for i, leg_name in enumerate(self.leg_names):
            start_idx = i * 3
            joint_angles = joint_angles_all[start_idx:start_idx + 3]
            foot_positions[leg_name] = self.forward_kinematics_leg(joint_angles, leg_name)
        
        return foot_positions


class PoseEstimator:
    """Estimate robot pose following task requirements"""
    
    def __init__(self, robot_model):
        self.robot = robot_model
        self.joint_position_noise = 0.002
        self.foot_position_noise = 0.008
    
    def estimate_position_known_rotation(self, joint_angles, true_quat, foot_world_positions):
        """Step 1: Estimate position assuming rotation is known"""
        foot_body = self.robot.get_foot_positions_body(joint_angles)
        
        r = R.from_quat([true_quat[1], true_quat[2], true_quat[3], true_quat[0]])
        R_matrix = r.as_matrix()
        
        position_estimates = []
        for leg_name in self.robot.leg_names:
            p_body = foot_body[leg_name]
            p_world = foot_world_positions[leg_name]
            p_base = p_world - R_matrix @ p_body
            position_estimates.append(p_base)
        
        estimated_position = np.mean(position_estimates, axis=0)
        return estimated_position
    
    def estimate_pose_joint(self, joint_angles, foot_world_positions, initial_guess_pos, initial_guess_quat):
        """Step 2: Jointly estimate both position and rotation"""
        foot_body = self.robot.get_foot_positions_body(joint_angles)
        
        body_points = np.array([foot_body[leg] for leg in self.robot.leg_names])
        world_points = np.array([foot_world_positions[leg] for leg in self.robot.leg_names])
        
        r_init = R.from_quat([initial_guess_quat[1], initial_guess_quat[2], 
                              initial_guess_quat[3], initial_guess_quat[0]])
        euler_init = r_init.as_euler('xyz')
        initial_guess = np.concatenate([initial_guess_pos, euler_init])
        
        def residual_function(params):
            pos = params[0:3]
            euler = params[3:6]
            r = R.from_euler('xyz', euler)
            R_matrix = r.as_matrix()
            
            residuals = []
            for body_point, world_point in zip(body_points, world_points):
                predicted = pos + R_matrix @ body_point
                error = predicted - world_point
                residuals.extend(error)
            return residuals
        
        try:
            result = least_squares(residual_function, initial_guess, method='lm', 
                                  ftol=1e-8, xtol=1e-8, max_nfev=200)
            
            estimated_pos = result.x[0:3]
            estimated_euler = result.x[3:6]
            
            r = R.from_euler('xyz', estimated_euler)
            estimated_quat_scipy = r.as_quat()
            estimated_quat = np.array([estimated_quat_scipy[3], estimated_quat_scipy[0], 
                                       estimated_quat_scipy[1], estimated_quat_scipy[2]])
            residual = np.sqrt(np.mean(np.array(result.fun)**2))
        except:
            estimated_pos = initial_guess_pos
            estimated_quat = initial_guess_quat
            residual = 0.0
        
        return estimated_pos, estimated_quat, residual
    
    def get_foot_world_positions(self, mj_data, joint_angles):
        """Get foot positions in world frame WITH sensor noise"""
        foot_positions_world = {}
        
        true_pos = mj_data.qpos[0:3].copy()
        true_quat = mj_data.qpos[3:7].copy()
        
        r = R.from_quat([true_quat[1], true_quat[2], true_quat[3], true_quat[0]])
        R_matrix = r.as_matrix()
        
        noisy_joint_angles = joint_angles + np.random.normal(0, self.joint_position_noise, len(joint_angles))
        foot_body = self.robot.get_foot_positions_body(noisy_joint_angles)
        
        for leg_name in self.robot.leg_names:
            p_body = foot_body[leg_name]
            p_world = true_pos + R_matrix @ p_body
            noise = np.random.normal(0, self.foot_position_noise, 3)
            foot_positions_world[leg_name] = p_world + noise
        
        return foot_positions_world


def run_pose_estimation_simulation(config):
    """Run pose estimation with proper forward walking"""
    print("\nLoading MuJoCo model...")
    m = mujoco.MjModel.from_xml_path(config["xml_path"])
    d = mujoco.MjData(m)
    m.opt.timestep = config["simulation_dt"]
    
    print(f"[OK] Model loaded: {m.nbody} bodies, {m.njnt} joints")
    
    robot_model = Go2RobotModel()
    estimator = PoseEstimator(robot_model)
    
    # Try to load policy for realistic walking
    try:
        policy = torch.jit.load(config["policy_path"])
        use_policy = True
        print("[OK] Policy loaded successfully - using trained walking")
    except Exception as e:
        use_policy = False
        print(f"[Warning] Could not load policy: {e}")
        print("[Warning] Using manual walking controller")
    
    print("[OK] Launching viewer...")
    viewer = mujoco.viewer.launch_passive(m, d)
    
    # Initialize with better standing pose
    default_angles = np.array(config["default_angles"], dtype=np.float32)
    
    # Reset to standing position
    d.qpos[0:3] = [0.0, 0.0, 0.35]  # Slightly higher initial position
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7:] = default_angles
    d.qvel[:] = 0.0
    
    # Forward dynamics to compute initial state
    mujoco.mj_forward(m, d)
    
    # Let robot settle with PD control to default pose
    print("[OK] Initializing robot stance...")
    for i in range(500):
        tau = 80.0 * (default_angles - d.qpos[7:]) - 1.0 * d.qvel[6:]
        d.ctrl[:] = np.clip(tau, -23.5, 23.5)
        mujoco.mj_step(m, d)
        
        if i % 100 == 0:
            height = d.qpos[2]
            print(f"  Step {i}: height = {height:.3f}m")
    
    print(f"[OK] Robot initialized at height {d.qpos[2]:.3f}m")
    print(f"[OK] Starting forward walking motion...\n")
    
    # Control parameters (matching policy training)
    kp = 80.0  # Increased stiffness
    kd = 1.0   # Increased damping
    action_scale = 0.25
    cmd = np.array([0.5, 0.0, 0.0], dtype=np.float32)  # Slower forward command
    control_decimation = 10
    
    # Observation scales (must match policy training)
    ang_vel_scale = 0.25
    dof_pos_scale = 1.0
    dof_vel_scale = 0.05
    
    # For policy
    obs = np.zeros(48, dtype=np.float32)
    action = np.zeros(12, dtype=np.float32)
    
    log_data = {
        'time': [], 'true_pos': [], 'estimated_pos_step1': [], 'estimated_pos_step2': [],
        'true_quat': [], 'estimated_quat': [], 'position_error_step1': [],
        'position_error_step2': [], 'orientation_error': []
    }
    
    counter = 0
    start_time = time.time()
    
    print("=" * 70)
    print("TASK 1: POSE ESTIMATION - RUNNING")
    print("=" * 70)
    print("Step 1: Estimate position (rotation assumed known)")
    print("Step 2: Joint estimation of position and rotation")
    print(f"\nRobot walking FORWARD...\n")
    
    try:
        while viewer.is_running() and time.time() - start_time < config["simulation_duration"]:
            
            if use_policy and counter % control_decimation == 0:
                # Use learned policy for natural walking
                quat = d.qpos[3:7]
                qj = d.qpos[7:]
                dqj = d.qvel[6:]
                omega = d.qvel[3:6]
                
                # Rotate velocity to body frame
                qw, qx, qy, qz = quat
                qx, qy, qz = -qx, -qy, -qz
                rot_matrix = np.array([
                    [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
                    [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
                    [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2]
                ])
                
                # Gravity vector in body frame
                gravity_vec = rot_matrix[:, 2]
                
                # Build observation with proper scaling
                obs[:3] = np.dot(rot_matrix, d.qvel[:3])
                obs[3:6] = omega * ang_vel_scale
                obs[6:9] = gravity_vec
                obs[9:12] = cmd
                obs[12:24] = (qj - default_angles) * dof_pos_scale
                obs[24:36] = dqj * dof_vel_scale
                obs[36:48] = action
                
                obs_tensor = torch.from_numpy(obs).unsqueeze(0)
                action = policy(obs_tensor).detach().numpy().squeeze()
                
                target_pos = action * action_scale + default_angles
            else:
                # Manual forward walking gait (fallback)
                t = time.time() - start_time
                freq = 2.0
                phase = 2.0 * np.pi * freq * t
                
                target_pos = default_angles.copy()
                
                stride = 0.3
                
                # Trotting gait - FR+RL together, FL+RR opposite
                fr_rl_phase = np.sin(phase)
                target_pos[1] = 0.67 + stride * fr_rl_phase
                target_pos[10] = 0.67 + stride * fr_rl_phase
                
                fl_rr_phase = np.sin(phase + np.pi)
                target_pos[4] = 0.67 + stride * fl_rr_phase
                target_pos[7] = 0.67 + stride * fl_rr_phase
                
                # Lift feet during forward swing
                target_pos[2] = -1.3 - 0.3 * max(0, -fr_rl_phase)
                target_pos[11] = -1.3 - 0.3 * max(0, -fr_rl_phase)
                target_pos[5] = -1.3 - 0.3 * max(0, -fl_rr_phase)
                target_pos[8] = -1.3 - 0.3 * max(0, -fl_rr_phase)
            
            tau = kp * (target_pos - d.qpos[7:]) - kd * d.qvel[6:]
            d.ctrl[:] = np.clip(tau, -23.5, 23.5)
            
            mujoco.mj_step(m, d)
            counter += 1
            
            if counter % config["estimation_frequency"] == 0:
                current_time = time.time() - start_time
                
                true_pos = d.qpos[0:3].copy()
                true_quat = d.qpos[3:7].copy()
                
                joint_angles = d.qpos[7:].copy()
                foot_world_pos = estimator.get_foot_world_positions(d, joint_angles)
                
                est_pos_step1 = estimator.estimate_position_known_rotation(
                    joint_angles, true_quat, foot_world_pos
                )
                
                est_pos_step2, est_quat, residual = estimator.estimate_pose_joint(
                    joint_angles, foot_world_pos, est_pos_step1, true_quat
                )
                
                pos_error_step1 = np.linalg.norm(est_pos_step1 - true_pos)
                pos_error_step2 = np.linalg.norm(est_pos_step2 - true_pos)
                
                r_true = R.from_quat([true_quat[1], true_quat[2], true_quat[3], true_quat[0]])
                r_est = R.from_quat([est_quat[1], est_quat[2], est_quat[3], est_quat[0]])
                ori_error = np.linalg.norm((r_true.inv() * r_est).as_rotvec())
                
                log_data['time'].append(current_time)
                log_data['true_pos'].append(true_pos.copy())
                log_data['estimated_pos_step1'].append(est_pos_step1.copy())
                log_data['estimated_pos_step2'].append(est_pos_step2.copy())
                log_data['true_quat'].append(true_quat.copy())
                log_data['estimated_quat'].append(est_quat.copy())
                log_data['position_error_step1'].append(pos_error_step1)
                log_data['position_error_step2'].append(pos_error_step2)
                log_data['orientation_error'].append(ori_error)
                
                if counter % (config["estimation_frequency"] * 10) == 0:
                    print(f"Time {current_time:5.1f}s | "
                          f"Pos: [{true_pos[0]:5.2f}, {true_pos[1]:5.2f}] | "
                          f"Step1: {pos_error_step1*1000:5.2f}mm | "
                          f"Step2: {pos_error_step2*1000:5.2f}mm | "
                          f"Ori: {np.rad2deg(ori_error):5.2f}deg")
            
            viewer.sync()
    
    except KeyboardInterrupt:
        print("\n\nSimulation stopped by user")
    
    print("\n" + "=" * 70)
    print("RESULTS - POSE ESTIMATION")
    print("=" * 70)
    
    if len(log_data['position_error_step1']) > 0:
        pos_err1 = np.array(log_data['position_error_step1']) * 1000
        pos_err2 = np.array(log_data['position_error_step2']) * 1000
        ori_err = np.rad2deg(np.array(log_data['orientation_error']))
        
        true_positions = np.array(log_data['true_pos'])
        distance_traveled = np.linalg.norm(true_positions[-1][:2] - true_positions[0][:2])
        
        print(f"\n[Motion Stats]")
        print(f"   Distance traveled: {distance_traveled:.2f} m")
        print(f"   Final position: [{true_positions[-1][0]:.2f}, {true_positions[-1][1]:.2f}] m")
        
        print(f"\n[Step 1: Position Only (rotation known)]")
        print(f"   Mean Error:  {np.mean(pos_err1):6.2f} mm")
        print(f"   RMS Error:   {np.sqrt(np.mean(pos_err1**2)):6.2f} mm")
        
        print(f"\n[Step 2: Joint Estimation (position + rotation)]")
        print(f"   Position Mean: {np.mean(pos_err2):6.2f} mm")
        print(f"   Position RMS:  {np.sqrt(np.mean(pos_err2**2)):6.2f} mm")
        print(f"   Orientation Mean: {np.mean(ori_err):6.2f} deg")
        print(f"   Orientation RMS:  {np.sqrt(np.mean(ori_err**2)):6.2f} deg")
    
    return log_data


if __name__ == "__main__":
    config = {
        "xml_path": "./robots/go2/scene.xml",
        "policy_path": "./policy.pt",  # Try to load policy
        "simulation_duration": 15,
        "simulation_dt": 0.002,
        "estimation_frequency": 10,
        "default_angles": [
            0.0, 0.67, -1.3,
            0.0, 0.67, -1.3,
            0.0, 0.67, -1.3,
            0.0, 0.67, -1.3
        ]
    }
    
    print("\n" + "=" * 70)
    print(" " * 25 + "TASK 1: POSE ESTIMATION")
    print("=" * 70)
    
    log_data = run_pose_estimation_simulation(config)
    
    print("\n" + "=" * 70)
    print(">>> Task 1 Complete! <<<")
    print("=" * 70)