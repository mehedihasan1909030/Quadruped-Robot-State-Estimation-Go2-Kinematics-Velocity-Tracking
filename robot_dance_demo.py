"""
robot_dance_demo.py - Go2 Robot Dance & Motion Demo
Make the robot perform fun motions: walk, run, jump, sit, dance!
"""

import time
import mujoco.viewer
import mujoco
import numpy as np
import torch


class Go2MotionController:
    """Fun motion controller for Go2 robot"""
    
    def __init__(self, default_angles):
        self.default_angles = default_angles
        self.time_start = time.time()
        
    def get_elapsed_time(self):
        return time.time() - self.time_start
    
    def standing_pose(self):
        """Normal standing position"""
        return self.default_angles.copy()
    
    def sitting_pose(self, t):
        """Dog sitting position"""
        pose = self.default_angles.copy()
        sit_amount = min(1.0, t / 1.0)  # Smooth transition
        
        # Bend rear legs more (sit down)
        pose[7] = 0.67 + 0.6 * sit_amount   # RR thigh
        pose[8] = -1.3 - 0.5 * sit_amount   # RR calf
        pose[10] = 0.67 + 0.6 * sit_amount  # RL thigh
        pose[11] = -1.3 - 0.5 * sit_amount  # RL calf
        
        # Front legs stay straight
        pose[1] = 0.67 - 0.2 * sit_amount   # FR thigh
        pose[4] = 0.67 - 0.2 * sit_amount   # FL thigh
        
        return pose
    
    def play_bow(self, t):
        """Dog play bow - butt up, chest down"""
        pose = self.default_angles.copy()
        bow_amount = np.sin(t * 3.0) * 0.5 + 0.5
        
        # Front legs bend down
        pose[1] = 0.67 + 0.3 * bow_amount   # FR thigh
        pose[2] = -1.3 - 0.3 * bow_amount   # FR calf
        pose[4] = 0.67 + 0.3 * bow_amount   # FL thigh
        pose[5] = -1.3 - 0.3 * bow_amount   # FL calf
        
        # Rear legs extend up
        pose[7] = 0.67 - 0.2 * bow_amount   # RR thigh
        pose[10] = 0.67 - 0.2 * bow_amount  # RL thigh
        
        return pose
    
    def jump(self, t):
        """Jumping motion"""
        phase = (t * 4.0) % (2 * np.pi)
        
        pose = self.default_angles.copy()
        
        if phase < np.pi:  # Crouch phase
            crouch = np.sin(phase) * 0.4
            pose[1] = 0.67 + crouch    # FR
            pose[4] = 0.67 + crouch    # FL
            pose[7] = 0.67 + crouch    # RR
            pose[10] = 0.67 + crouch   # RL
            
            pose[2] = -1.3 - crouch * 0.5   # Calves
            pose[5] = -1.3 - crouch * 0.5
            pose[8] = -1.3 - crouch * 0.5
            pose[11] = -1.3 - crouch * 0.5
        else:  # Extend phase (jump)
            extend = -np.sin(phase - np.pi) * 0.6
            pose[1] = 0.67 + extend
            pose[4] = 0.67 + extend
            pose[7] = 0.67 + extend
            pose[10] = 0.67 + extend
            
            pose[2] = -1.3 + extend * 0.3
            pose[5] = -1.3 + extend * 0.3
            pose[8] = -1.3 + extend * 0.3
            pose[11] = -1.3 + extend * 0.3
        
        return pose
    
    def shake_paw(self, t):
        """Lift front right paw and wave"""
        pose = self.default_angles.copy()
        wave = np.sin(t * 6.0) * 0.3
        
        # Lift FR leg
        pose[1] = 0.67 - 0.5        # Thigh up
        pose[2] = -1.3 + 0.8        # Calf bent
        pose[0] = wave              # Hip wave side to side
        
        # Shift weight to other legs
        pose[4] = 0.67 + 0.2   # FL supports more
        pose[7] = 0.67 + 0.1   # RR
        pose[10] = 0.67 + 0.1  # RL
        
        return pose
    
    def dance_wiggle(self, t):
        """Side to side wiggle dance"""
        pose = self.default_angles.copy()
        wiggle = np.sin(t * 5.0) * 0.25
        
        # Alternate hip movements
        pose[0] = wiggle       # FR hip
        pose[3] = -wiggle      # FL hip
        pose[6] = -wiggle      # RR hip
        pose[9] = wiggle       # RL hip
        
        # Add some bounce
        bounce = np.abs(np.sin(t * 5.0)) * 0.15
        for i in [1, 4, 7, 10]:  # All thighs
            pose[i] = 0.67 + bounce
        
        return pose
    
    def spin(self, t):
        """Spinning in place"""
        pose = self.default_angles.copy()
        phase = t * 3.0
        
        # Alternating leg pattern for spinning
        fr_phase = np.sin(phase)
        fl_phase = np.sin(phase + np.pi)
        
        pose[1] = 0.67 + 0.3 * fr_phase   # FR
        pose[4] = 0.67 + 0.3 * fl_phase   # FL
        pose[7] = 0.67 + 0.3 * fl_phase   # RR (opposite of FR)
        pose[10] = 0.67 + 0.3 * fr_phase  # RL (opposite of FL)
        
        # Lift feet during swing
        pose[2] = -1.3 - 0.2 * max(0, fr_phase)
        pose[5] = -1.3 - 0.2 * max(0, fl_phase)
        pose[8] = -1.3 - 0.2 * max(0, fl_phase)
        pose[11] = -1.3 - 0.2 * max(0, fr_phase)
        
        return pose
    
    def trot(self, t, speed=1.0):
        """Trotting gait (walking/running)"""
        pose = self.default_angles.copy()
        phase = 2.0 * np.pi * speed * t
        
        stride = 0.4 if speed > 1.5 else 0.3
        
        fr_rl_phase = np.sin(phase)
        fl_rr_phase = np.sin(phase + np.pi)
        
        # Thigh movements
        pose[1] = 0.67 + stride * fr_rl_phase    # FR
        pose[4] = 0.67 + stride * fl_rr_phase    # FL
        pose[7] = 0.67 + stride * fl_rr_phase    # RR
        pose[10] = 0.67 + stride * fr_rl_phase   # RL
        
        # Lift feet during swing
        lift = 0.3 if speed > 1.5 else 0.2
        pose[2] = -1.3 - lift * max(0, -fr_rl_phase)
        pose[5] = -1.3 - lift * max(0, -fl_rr_phase)
        pose[8] = -1.3 - lift * max(0, -fl_rr_phase)
        pose[11] = -1.3 - lift * max(0, -fr_rl_phase)
        
        return pose
    
    def excited_hop(self, t):
        """Excited hopping like happy dog"""
        pose = self.default_angles.copy()
        hop_phase = (t * 6.0) % (2 * np.pi)
        
        # All legs move together
        hop = -np.sin(hop_phase) * 0.5
        
        for i in [1, 4, 7, 10]:  # All thighs
            pose[i] = 0.67 + hop
        
        for i in [2, 5, 8, 11]:  # All calves
            pose[i] = -1.3 - hop * 0.3
        
        # Add hip wiggle
        wiggle = np.sin(t * 8.0) * 0.15
        pose[0] = wiggle
        pose[3] = -wiggle
        pose[6] = wiggle
        pose[9] = -wiggle
        
        return pose


def run_dance_demo(config):
    """Run the dance demo with various motions"""
    print("\n" + "=" * 70)
    print(" " * 20 + "GO2 ROBOT DANCE DEMO")
    print("=" * 70)
    
    # Load model
    m = mujoco.MjModel.from_xml_path(config["xml_path"])
    d = mujoco.MjData(m)
    m.opt.timestep = config["simulation_dt"]
    
    # Try to load policy (optional)
    use_policy = False
    try:
        policy = torch.jit.load(config["policy_path"])
        use_policy = True
        print("[OK] Policy loaded - will use for walking/running segments")
    except:
        print("[OK] No policy - using manual gaits")
    
    viewer = mujoco.viewer.launch_passive(m, d)
    
    # Initialize
    default_angles = np.array(config["default_angles"], dtype=np.float32)
    d.qpos[0:3] = [0.0, 0.0, 0.35]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7:] = default_angles
    d.qvel[:] = 0.0
    
    mujoco.mj_forward(m, d)
    
    # Settle
    print("\n[OK] Initializing robot...")
    for i in range(500):
        tau = 80.0 * (default_angles - d.qpos[7:]) - 1.0 * d.qvel[6:]
        d.ctrl[:] = np.clip(tau, -23.5, 23.5)
        mujoco.mj_step(m, d)
    
    print(f"[OK] Robot ready at height {d.qpos[2]:.3f}m\n")
    
    # Motion controller
    controller = Go2MotionController(default_angles)
    
    # Control parameters
    kp = 80.0
    kd = 1.0
    
    # Demo sequence with timing
    demo_sequence = [
        (0, 3, "standing", "Standing still"),
        (3, 6, "sit", "Sitting down like a good dog"),
        (6, 9, "shake_paw", "Shaking paw - hello!"),
        (9, 12, "play_bow", "Play bow - ready to play!"),
        (12, 15, "walk", "Walking forward"),
        (15, 18, "run", "Running faster!"),
        (18, 21, "dance", "Dancing - wiggle wiggle!"),
        (21, 24, "jump", "Jumping up and down!"),
        (24, 27, "spin", "Spinning around!"),
        (27, 30, "excited", "Excited hopping - I'm happy!"),
        (30, 33, "standing", "Back to standing - good dog!")
    ]
    
    print("=" * 70)
    print("STARTING DANCE SHOW!")
    print("=" * 70)
    
    counter = 0
    start_time = time.time()
    current_motion_idx = 0
    
    # Policy control variables
    if use_policy:
        obs = np.zeros(48, dtype=np.float32)
        action = np.zeros(12, dtype=np.float32)
        cmd_walk = np.array([0.5, 0.0, 0.0], dtype=np.float32)
        cmd_run = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    
    try:
        while viewer.is_running():
            elapsed = time.time() - start_time
            
            # Check if we should move to next motion
            if current_motion_idx < len(demo_sequence):
                start_t, end_t, motion_type, description = demo_sequence[current_motion_idx]
                
                # Print motion change
                if abs(elapsed - start_t) < 0.1 and counter % 10 == 0:
                    print(f"\n[{elapsed:.1f}s] {description}")
                
                # Execute motion
                motion_time = elapsed - start_t
                
                if motion_type == "standing":
                    target_pos = controller.standing_pose()
                
                elif motion_type == "sit":
                    target_pos = controller.sitting_pose(motion_time)
                
                elif motion_type == "shake_paw":
                    target_pos = controller.shake_paw(motion_time)
                
                elif motion_type == "play_bow":
                    target_pos = controller.play_bow(motion_time)
                
                elif motion_type == "walk":
                    if use_policy and counter % 10 == 0:
                        quat = d.qpos[3:7]
                        qw, qx, qy, qz = quat
                        qx, qy, qz = -qx, -qy, -qz
                        rot = np.array([
                            [1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
                            [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
                            [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]
                        ])
                        obs[:3] = rot @ d.qvel[:3]
                        obs[3:6] = d.qvel[3:6] * 0.25
                        obs[6:9] = rot[:, 2]
                        obs[9:12] = cmd_walk
                        obs[12:24] = (d.qpos[7:] - default_angles)
                        obs[24:36] = d.qvel[6:] * 0.05
                        obs[36:48] = action
                        action = policy(torch.from_numpy(obs).unsqueeze(0)).detach().numpy().squeeze()
                        target_pos = action * 0.25 + default_angles
                    else:
                        target_pos = controller.trot(motion_time, speed=1.0)
                
                elif motion_type == "run":
                    if use_policy and counter % 10 == 0:
                        quat = d.qpos[3:7]
                        qw, qx, qy, qz = quat
                        qx, qy, qz = -qx, -qy, -qz
                        rot = np.array([
                            [1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
                            [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
                            [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]
                        ])
                        obs[:3] = rot @ d.qvel[:3]
                        obs[3:6] = d.qvel[3:6] * 0.25
                        obs[6:9] = rot[:, 2]
                        obs[9:12] = cmd_run
                        obs[12:24] = (d.qpos[7:] - default_angles)
                        obs[24:36] = d.qvel[6:] * 0.05
                        obs[36:48] = action
                        action = policy(torch.from_numpy(obs).unsqueeze(0)).detach().numpy().squeeze()
                        target_pos = action * 0.25 + default_angles
                    else:
                        target_pos = controller.trot(motion_time, speed=2.0)
                
                elif motion_type == "dance":
                    target_pos = controller.dance_wiggle(motion_time)
                
                elif motion_type == "jump":
                    target_pos = controller.jump(motion_time)
                
                elif motion_type == "spin":
                    target_pos = controller.spin(motion_time)
                
                elif motion_type == "excited":
                    target_pos = controller.excited_hop(motion_time)
                
                # Move to next motion
                if elapsed >= end_t:
                    current_motion_idx += 1
            
            else:
                # Demo finished
                if counter % 100 == 0:
                    print(f"\Demo complete! Total time: {elapsed:.1f}s")
                    print("   Close viewer to exit or watch it loop!")
                # Loop back to start
                current_motion_idx = 0
                start_time = time.time()
            
            # Apply control
            tau = kp * (target_pos - d.qpos[7:]) - kd * d.qvel[6:]
            d.ctrl[:] = np.clip(tau, -23.5, 23.5)
            
            mujoco.mj_step(m, d)
            viewer.sync()
            counter += 1
            
            time.sleep(0.001)
    
    except KeyboardInterrupt:
        print("\nDemo stopped by user")
    
    print("\n" + "=" * 70)
    print("Thanks for watching the dance show!")
    print("=" * 70)


if __name__ == "__main__":
    config = {
        "xml_path": "./robots/go2/scene.xml",
        "policy_path": "./policy.pt",
        "simulation_dt": 0.002,
        "default_angles": [
            0.0, 0.67, -1.3,
            0.0, 0.67, -1.3,
            0.0, 0.67, -1.3,
            0.0, 0.67, -1.3
        ]
    }
    
    print("Welcome to the Go2 Robot Dance Demo!")
    print("Watch the robot perform various dog-like motions!")
    print("Press Ctrl+C to stop\n")
    
    run_dance_demo(config)