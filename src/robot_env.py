import threading
import time
import mujoco
import numpy as np

import config
from kinematics import DifferentialIK
from scene_state import get_all_blocks_status
from scenes import apply_scene


class RobotEnv:
    """Zarządza środowiskiem MuJoCo, stanem robota UR5e + 2F-85 oraz prymitywami ruchu."""

    def __init__(self, scene_name: str = "default"):
        self.model, self.data, self.gripper_actuator_id = self._build_model(scene_name)

        ctrl_range = self.model.actuator_ctrlrange[self.gripper_actuator_id]
        self.gripper_min_ctrl = float(ctrl_range[0])
        self.gripper_max_ctrl = float(ctrl_range[1])

        self.q_home = np.array(config.Q_HOME, dtype=float)
        self.data.qpos[:6] = self.q_home
        self.data.ctrl[:6] = self.q_home
        self.data.ctrl[self.gripper_actuator_id] = self.gripper_min_ctrl
        mujoco.mj_forward(self.model, self.data)

        self.ik = DifferentialIK(self.model, self.data)
        self.home_rot = self.data.site_xmat[self.ik.site_id].reshape(3, 3).copy()

        self.q_target = self.q_home.copy()
        self.gripper_target = self.gripper_min_ctrl
        self.lock = threading.Lock()

    def _build_model(self, scene_name: str):
        robot = mujoco.MjSpec.from_file(str(config.ROBOT_PATH))
        gripper = mujoco.MjSpec.from_file(str(config.GRIPPER_PATH))

        robot.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        robot.option.impratio = 10
        robot.attach(
            gripper,
            prefix="gripper_",
            site=robot.site("attachment_site"),
        )

        apply_scene(robot, scene_name)

        model = robot.compile()
        data = mujoco.MjData(model)
        gripper_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_fingers_actuator"
        )
        print(f"Załadowano scenę '{scene_name}'. Gripper actuator ID: {gripper_id}")
        return model, data, gripper_id

    def step(self):
        """Wykonuje jeden krok fizyki z ograniczeniem prędkości aktuatorów."""
        dt = self.model.opt.timestep
        with self.lock:
            arm_diff = self.q_target - self.data.ctrl[:6]
            max_arm_step = config.MAX_JOINT_VELOCITY * dt
            self.data.ctrl[:6] += np.clip(arm_diff, -max_arm_step, max_arm_step)

            g_diff = self.gripper_target - self.data.ctrl[self.gripper_actuator_id]
            max_g_step = config.MAX_GRIPPER_VELOCITY * dt
            self.data.ctrl[self.gripper_actuator_id] += np.clip(g_diff, -max_g_step, max_g_step)

            mujoco.mj_step(self.model, self.data)

    def wait_for_arm(
        self, timeout: float = 8.0, ctrl_tol: float = 1e-3, pos_tol: float = 0.04, vel_tol: float = 0.03
    ) -> bool:
        start = time.time()
        while time.time() - start < timeout:
            with self.lock:
                ctrl_err = np.linalg.norm(self.data.ctrl[:6] - self.q_target)
                pos_err = np.linalg.norm(self.data.qpos[:6] - self.q_target)
                vel_norm = np.linalg.norm(self.data.qvel[:6])
            if ctrl_err < ctrl_tol and pos_err < pos_tol and vel_norm < vel_tol:
                time.sleep(0.1)
                return True
            time.sleep(0.02)
        return False

    def set_gripper_and_wait(self, target_ctrl: float, timeout: float = 3.0):
        with self.lock:
            self.gripper_target = float(target_ctrl)

        start = time.time()
        while time.time() - start < timeout:
            with self.lock:
                curr = self.data.ctrl[self.gripper_actuator_id]
            if abs(curr - target_ctrl) < 1.0:
                time.sleep(0.35)
                return
            time.sleep(0.02)

    def move_to_pose(self, target_pos: np.ndarray, target_rot: np.ndarray) -> bool:
        with self.lock:
            q_start = self.data.qpos[:6].copy()
            qpos_full = self.data.qpos.copy()

        q_sol, success = self.ik.solve_ik_6d(
            target_pos, target_rot, q_start, qpos_full=qpos_full, max_steps=250
        )
        if not success:
            return False

        with self.lock:
            self.q_target = q_sol.copy()

        ok = self.wait_for_arm()
        if not ok:
            with self.lock:
                self.q_target = self.data.qpos[:6].copy()
        return ok

    # --- Wysokopoziomowe komendy dla serwera ZMQ ---

    def control_joint(self, joint_idx: int, val: float, unit: str = "degrees", mode: str = "relative") -> tuple[bool, str]:
        if joint_idx is None or not (1 <= joint_idx <= 6):
            return False, f"Nieprawidłowy numer przegubu: {joint_idx}"

        angle_rad = np.radians(val) if unit == "degrees" else float(val)
        idx = joint_idx - 1
        with self.lock:
            if mode == "relative":
                self.q_target[idx] += angle_rad
            else:
                self.q_target[idx] = angle_rad
            target_val = self.q_target[idx]

        self.wait_for_arm()
        mode_str = "względnie o" if mode == "relative" else "bezwzględnie na"
        return True, f"Przegub {joint_idx} zmieniony {mode_str} {val} {unit} (Cel: {np.degrees(target_val):.1f}°)."

    def control_gripper(self, action: str, value: float = 0.0) -> tuple[bool, str]:
        if action == "open":
            self.set_gripper_and_wait(self.gripper_min_ctrl)
            return True, "Chwytak otwarty."
        if action == "close":
            self.set_gripper_and_wait(self.gripper_max_ctrl)
            return True, "Chwytak zamknięty."
        if action == "set":
            pct = np.clip(value, 0.0, 100.0) / 100.0
            target = self.gripper_min_ctrl + pct * (self.gripper_max_ctrl - self.gripper_min_ctrl)
            self.set_gripper_and_wait(target)
            return True, f"Ustawiono otwarcie chwytaka na {value}%."
        return False, f"Nieznana akcja chwytaka: {action}"

    def move_effector_by(self, dx: float, dy: float, dz: float) -> tuple[bool, str]:
        with self.lock:
            current_pos = self.data.site_xpos[self.ik.site_id].copy()
            current_rot = self.data.site_xmat[self.ik.site_id].reshape(3, 3).copy()

        if self.move_to_pose(current_pos + np.array([dx, dy, dz]), current_rot):
            return True, f"Przesunięto efektor o [{dx}, {dy}, {dz}] m"
        return False, "Pozycja poza zasięgiem robota lub osobliwość."

    def get_blocks_state(self) -> dict:
        with self.lock:
            return get_all_blocks_status(self.model, self.data)

    def take_at(self, x: float, y: float, z: float) -> tuple[bool, str]:
        z_grasp = max(z + 0.01, 0.028)

        self.set_gripper_and_wait(self.gripper_min_ctrl)
        if not self.move_to_pose(np.array([x, y, z_grasp + 0.12]), self.home_rot):
            return False, f"Nie udało się dojechać nad klocek [{x}, {y}, {z}]."

        if not self.move_to_pose(np.array([x, y, z_grasp]), self.home_rot):
            return False, f"Nie udało się opuścić chwytaka do klocka [{x}, {y}, {z}]."

        self.set_gripper_and_wait(self.gripper_max_ctrl)
        self.move_to_pose(np.array([x, y, z_grasp + 0.15]), self.home_rot)
        return True, f"Pobrano klocek z pozycji [{x}, {y}, {z}] i podniesiono."

    def put_at(self, x: float, y: float, z: float) -> tuple[bool, str]:
        z_place = max(z + 0.01, 0.028) + 0.002

        if not self.move_to_pose(np.array([x, y, z_place + 0.12]), self.home_rot):
            return False, f"Nie udało się dojechać nad miejsce odłożenia [{x}, {y}, {z}]."

        if not self.move_to_pose(np.array([x, y, z_place]), self.home_rot):
            return False, f"Nie udało się opuścić klocka na pozycję [{x}, {y}, {z}]."

        self.set_gripper_and_wait(self.gripper_min_ctrl)
        self.move_to_pose(np.array([x, y, z_place + 0.15]), self.home_rot)
        return True, f"Odłożono klocek na pozycji [{x}, {y}, {z}] i podniesiono końcówkę."