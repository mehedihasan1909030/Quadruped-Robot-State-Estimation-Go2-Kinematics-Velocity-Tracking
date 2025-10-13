"""
task2_velocity_estimation.py - FIXED VERSION
Task: Estimate robot's local linear velocity from joint velocity of stance foot
Constraint: Only sensor information from mjData accessible (qpos/qvel inaccessible)
Uses: joint sensors, IMU (angular velocity), contact sensors
Uses policy.pt for natural walking motion
"""

import time
import mujoco.viewer
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt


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
        """Calculate foot position in body frame"""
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


class VelocityEstimatorFromSensors:
    """Estimate velocity using ONLY sensor data (no qpos/qvel access)"""
    
    def __init__(self, robot_model):
        self.robot = robot_model
        self.epsilon = 1e-6
        self.joint_pos_noise = 0.002
        self.joint_vel_noise = 0.015
        self.gyro_noise = 0.008
    
    def get_sensor_data(self, mj_data):
        """Extract sensor readings WITH realistic noise"""
        sensor_data = {}
        
        sensor_data['joint_pos'] = np.zeros(12)
        sensor_data['joint_vel'] = np.zeros(12)
        
        for i in range(12):
            sensor_data['joint_pos'][i] = mj_data.sensordata[i] + np.random.normal(0, self.joint_pos_noise)
            sensor_data['joint_vel'][i] = mj_data.sensordata[12 + i] + np.random.normal(0, self.joint_vel_noise)
        
        sensor_data['angular_velocity'] = mj_data.sensordata[24:27].copy() + np.random.normal(0, self.gyro_noise, 3)
        sensor_data['foot_contacts'] = self.detect_contacts_from_sensors(mj_data)
        
        return sensor_data
    
    def detect_contacts_from_sensors(self, mj_data):
        """Detect which feet are in contact"""
        contacts = np.zeros(4, dtype=bool)
        
        for i in range(min(mj_data.ncon, 10)):
            if i < 4:
                force = np.linalg.norm(mj_data.contact[i].frame[:3])
                if force > 1.0:
                    contacts[i % 4] = True
        
        if not np.any(contacts):
            contacts[:] = True
        
        return contacts
    
    def compute_foot_jacobian(self, joint_angles, leg_name):
        """Compute Jacobian numerically"""
        jacobian = np.zeros((3, 3))
        foot_pos_0 = self.robot.forward_kinematics_leg(joint_angles, leg_name)
        
        for j in range(3):
            joint_angles_pert = joint_angles.copy()
            joint_angles_pert[j] += self.epsilon
            foot_pos_pert = self.robot.forward_kinematics_leg(joint_angles_pert, leg_name)
            jacobian[:, j] = (foot_pos_pert - foot_pos_0) / self.epsilon
        
        return jacobian
    
    def estimate_velocity_from_stance_foot(self, joint_pos, joint_vel, angular_vel, leg_name):
        """
        Estimate body velocity from stance foot
        
        For stance foot: v_foot_world = 0
        v_body = -omega x r - J * q_dot
        """
        foot_pos_body = self.robot.forward_kinematics_leg(joint_pos, leg_name)
        J = self.compute_foot_jacobian(joint_pos, leg_name)
        
        foot_vel_joint = J @ joint_vel
        omega_cross_r = np.cross(angular_vel, foot_pos_body)
        velocity_body = -omega_cross_r - foot_vel_joint
        
        return velocity_body
    
    def estimate_velocity(self, sensor_data):
        """Estimate robot velocity using all stance feet"""
        joint_pos_all = sensor_data['joint_pos']
        joint_vel_all = sensor_data['joint_vel']
        angular_vel = sensor_data['angular_velocity']
        foot_contacts = sensor_data['foot_contacts']
        
        velocity_estimates = []
        stance_legs = []
        
        for i, leg_name in enumerate(self.robot.leg_names):
            if foot_contacts[i]:
                start_idx = i * 3
                joint_pos = joint_pos_all[start_idx:start_idx + 3]
                joint_vel = joint_vel_all[start_idx:start_idx + 3]
                
                vel_est = self.estimate_velocity_from_stance_foot(
                    joint_pos, joint_vel, angular_vel, leg_name
                )
                velocity_estimates.append(vel_est)
                stance_legs.append(leg_name)
        
        if len(velocity_estimates) > 0:
            velocity_body = np.mean(velocity_estimates, axis=0)
        else:
            velocity_body = np.zeros(3)
        
        return velocity_body, len(velocity_estimates), stance_legs


def rotate_vector_by_quaternion(vector, quaternion):
    """Rotate a vector by a quaternion"""
    qw, qx, qy, qz = quaternion
    qx, qy, qz = -qx, -qy, -qz
    
    qq = np.array([
        [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2]
    ])
    return np.dot(qq, vector)


def run_velocity_estimation_simulation(config):
    """Run velocity estimation using only sensor data with forward walking"""
    m = mujoco.MjModel.from_xml_path(config["xml_path"])
    d = mujoco.MjData(m)
    m.opt.timestep = config["simulation_dt"]
    
    # Try to load policy
    try:
        policy = torch.jit.load(config["policy_path"])
        use_policy = True
        print("[OK] Policy loaded successfully - using trained walking")
    except Exception as e:
        use_policy = False
        print(f"[Warning] Could not load policy: {e}")
        print("[Warning] Using manual walking controller")
    
    print("[OK] Setting up sensors...")
    
    robot_model = Go2RobotModel()
    estimator = VelocityEstimatorFromSensors(robot_model)
    
    viewer = mujoco.viewer.launch_passive(m, d)
    
    # Initialize with better standing pose
    default_angles = np.array(config["default_angles"], dtype=np.float32)
    
    d.qpos[0:3] = [0.0, 0.0, 0.35]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7:] = default_angles
    d.qvel[:] = 0.0
    
    mujoco.mj_forward(m, d)
    
    # Let robot settle
    print("[OK] Initializing robot stance...")
    for i in range(500):
        tau = 80.0 * (default_angles - d.qpos[7:]) - 1.0 * d.qvel[6:]
        d.ctrl[:] = np.clip(tau, -23.5, 23.5)
        mujoco.mj_step(m, d)
        
        if i % 100 == 0:
            print(f"  Step {i}: height = {d.qpos[2]:.3f}m")
    
    print(f"[OK] Robot initialized at height {d.qpos[2]:.3f}m")
    print("[OK] Starting forward walking motion...\n")
    
    # Control parameters (matching policy training)
    kp = 80.0
    kd = 1.0
    action_scale = 0.25
    cmd = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    control_decimation = 10
    
    # Observation scales
    ang_vel_scale = 0.25
    dof_pos_scale = 1.0
    dof_vel_scale = 0.05
    
    obs = np.zeros(48, dtype=np.float32)
    action = np.zeros(12, dtype=np.float32)
    
    log_data = {
        'time': [], 'true_vel_body': [], 'estimated_vel_body': [],
        'velocity_error': [], 'num_stance_feet': [], 'stance_legs': []
    }
    
    counter = 0
    start_time = time.time()
    
    print("=" * 70)
    print("TASK 2: VELOCITY ESTIMATION - RUNNING")
    print("=" * 70)
    print("Using ONLY sensor data (joint sensors + IMU + contact)")
    print("Robot walking FORWARD...\n")
    
    try:
        while viewer.is_running() and time.time() - start_time < config["simulation_duration"]:
            step_start = time.time()
            
            if use_policy and counter % control_decimation == 0:
                # Use learned policy
                quat = d.qpos[3:7]
                qj = d.qpos[7:]
                dqj = d.qvel[6:]
                omega = d.qvel[3:6]
                
                qw, qx, qy, qz = quat
                qx, qy, qz = -qx, -qy, -qz
                rot_matrix = np.array([
                    [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
                    [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
                    [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2]
                ])
                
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
                # Manual forward walking (fallback)
                t = time.time() - start_time
                freq = 2.0
                phase = 2.0 * np.pi * freq * t
                
                target_pos = default_angles.copy()
                
                stride = 0.3
                
                fr_rl_phase = np.sin(phase)
                target_pos[1] = 0.67 + stride * fr_rl_phase
                target_pos[10] = 0.67 + stride * fr_rl_phase
                
                fl_rr_phase = np.sin(phase + np.pi)
                target_pos[4] = 0.67 + stride * fl_rr_phase
                target_pos[7] = 0.67 + stride * fl_rr_phase
                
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
                
                # Ground truth
                true_vel_world = d.qvel[0:3].copy()
                quat = d.qpos[3:7]
                true_vel_body = rotate_vector_by_quaternion(true_vel_world, quat)
                
                # Get sensor data only
                sensor_data = estimator.get_sensor_data(d)
                est_vel_body, num_stance, stance_legs = estimator.estimate_velocity(sensor_data)
                
                velocity_error = np.linalg.norm(est_vel_body - true_vel_body)
                
                log_data['time'].append(current_time)
                log_data['true_vel_body'].append(true_vel_body.copy())
                log_data['estimated_vel_body'].append(est_vel_body.copy())
                log_data['velocity_error'].append(velocity_error)
                log_data['num_stance_feet'].append(num_stance)
                log_data['stance_legs'].append(stance_legs)
                
                if counter % (config["estimation_frequency"] * 10) == 0:
                    true_mag = np.linalg.norm(true_vel_body)
                    est_mag = np.linalg.norm(est_vel_body)
                    
                    print(f"Time {current_time:5.1f}s | "
                          f"Pos: [{d.qpos[0]:5.2f}, {d.qpos[1]:5.2f}] | "
                          f"True: {true_mag:.3f} m/s | "
                          f"Est: {est_mag:.3f} m/s | "
                          f"Error: {velocity_error:.3f} m/s | "
                          f"Stance: {num_stance}")
            
            viewer.sync()
            
            time_until_next = m.opt.timestep - (time.time() - step_start)
            if time_until_next > 0:
                time.sleep(time_until_next)
    
    except KeyboardInterrupt:
        print("\n\nSimulation stopped by user")
    
    print("\n" + "=" * 70)
    print("VELOCITY ESTIMATION RESULTS")
    print("=" * 70)
    
    if len(log_data['velocity_error']) > 0:
        vel_errors = np.array(log_data['velocity_error'])
        true_vels = np.array(log_data['true_vel_body'])
        est_vels = np.array(log_data['estimated_vel_body'])
        
        true_mag = np.linalg.norm(true_vels, axis=1)
        est_mag = np.linalg.norm(est_vels, axis=1)
        
        print(f"\n[Velocity Estimation Performance]")
        print(f"   True Velocity Mean:  {np.mean(true_mag):.4f} m/s")
        print(f"   Est Velocity Mean:   {np.mean(est_mag):.4f} m/s")
        
        print(f"\n[Absolute Error]")
        print(f"   Mean Error:  {np.mean(vel_errors):.4f} m/s")
        print(f"   RMS Error:   {np.sqrt(np.mean(vel_errors**2)):.4f} m/s")
        print(f"   Max Error:   {np.max(vel_errors):.4f} m/s")
        
        print(f"\n[Method]")
        print(f"   Stance foot kinematics estimation")
        print(f"   Average stance feet: {np.mean(log_data['num_stance_feet']):.1f}")
        print(f"   Sensor-only approach (no qpos/qvel access)")
    
    return log_data


if __name__ == "__main__":
    config = {
        "xml_path": "./robots/go2/scene.xml",
        "policy_path": "./policy.pt",  # Try to load policy
        "simulation_duration": 30,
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
    print(" " * 20 + "TASK 2: VELOCITY ESTIMATION")
    print("=" * 70)
    
    log_data = run_velocity_estimation_simulation(config)
    
    print("\n" + "=" * 70)
    print(">>> Task 2 Complete! <<<")
    print("=" * 70)