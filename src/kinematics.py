import numpy as np
import mujoco


class DifferentialIK:
    """IK różniczkowe 6D z dynamicznym tłumieniem osobliwości dla UR5e."""

    def __init__(self, model, ik_data, site_name="gripper_pinch", num_joints=6, base_damping=0.01):
        self.model = model
        self.data = ik_data
        self.site_name = site_name
        self.num_joints = num_joints
        self.base_damping = base_damping

        self.site_id = self._resolve_site_id(site_name)
        self._jacp_buf = np.zeros((3, model.nv))
        self._jacr_buf = np.zeros((3, model.nv))

    def _resolve_site_id(self, preferred_name: str) -> int:
        for candidate in (preferred_name, "pinch", "attachment_site", "tcp"):
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, candidate)
            if sid != -1:
                return sid

        for i in range(self.model.nsite):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, i) or ""
            if any(key in name.lower() for key in ("pinch", "tcp", "grip")):
                return i

        raise RuntimeError("Nie znaleziono punktu TCP (site) chwytaka w modelu MuJoCo.")

    def get_jacobian_6d(self) -> np.ndarray:
        mujoco.mj_jacSite(self.model, self.data, self._jacp_buf, self._jacr_buf, self.site_id)
        return np.vstack([self._jacp_buf[:, :self.num_joints], self._jacr_buf[:, :self.num_joints]])

    def get_dynamic_damping(self, J: np.ndarray) -> float:
        det = max(0.0, float(np.linalg.det(J @ J.T)))
        manipulability = np.sqrt(det)
        threshold = 0.02
        if manipulability < threshold:
            factor = (threshold - manipulability) / threshold
            return float(self.base_damping + 0.1 * factor)
        return float(self.base_damping)

    def damped_pseudo_inverse(self, J: np.ndarray) -> np.ndarray:
        m, _ = J.shape
        damping = self.get_dynamic_damping(J)
        reg = (damping ** 2) * np.eye(m)
        return J.T @ np.linalg.inv(J @ J.T + reg)

    @staticmethod
    def _orientation_error(target_rot: np.ndarray, curr_rot: np.ndarray) -> np.ndarray:
        R_diff = target_rot @ curr_rot.T
        cos_theta = np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0)
        theta = float(np.arccos(cos_theta))

        if theta < 1e-6:
            return np.zeros(3)
        if np.pi - theta < 1e-4:
            diag = np.maximum(0.0, (np.diag(R_diff) + 1.0) / 2.0)
            return theta * np.sqrt(diag)

        skew = (R_diff - R_diff.T) / (2.0 * np.sin(theta))
        return theta * np.array([skew[2, 1], skew[0, 2], skew[1, 0]])

    def _run_ik_loop(self, target_pos: np.ndarray, target_rot: np.ndarray, q_seed: np.ndarray, max_steps: int) -> tuple[np.ndarray, bool]:
        q_calc = q_seed.copy()

        for _ in range(max_steps):
            self.data.qpos[:self.num_joints] = q_calc
            mujoco.mj_forward(self.model, self.data)

            curr_pos = self.data.site_xpos[self.site_id].copy()
            curr_rot = self.data.site_xmat[self.site_id].reshape(3, 3).copy()

            err_pos = target_pos - curr_pos
            err_rot = self._orientation_error(target_rot, curr_rot)

            if np.linalg.norm(err_pos) < 1e-3 and np.linalg.norm(err_rot) < 1e-2:
                return q_calc, True

            pos_norm = np.linalg.norm(err_pos)
            if pos_norm > 0.05:
                err_pos = err_pos * (0.05 / pos_norm)

            rot_norm = np.linalg.norm(err_rot)
            if rot_norm > 0.15:
                err_rot = err_rot * (0.15 / rot_norm)

            err_6d = np.hstack([err_pos, err_rot])
            J = self.get_jacobian_6d()
            J_inv = self.damped_pseudo_inverse(J)
            q_calc += J_inv @ (0.8 * err_6d)

            for j in range(self.num_joints):
                if self.model.jnt_limited[j]:
                    low, high = self.model.jnt_range[j]
                    q_calc[j] = np.clip(q_calc[j], low, high)

        return q_calc, False

    def solve_ik_6d(self, target_pos: np.ndarray, target_rot: np.ndarray, q_init: np.ndarray, max_steps=250) -> tuple[np.ndarray, bool]:
        q_sol, ok = self._run_ik_loop(target_pos, target_rot, q_init, max_steps)
        if ok:
            return q_sol, True

        # Awaryjny start z konfiguracji łokieć-w-górę obróconej w stronę celu
        yaw = float(np.arctan2(target_pos[1], target_pos[0]))
        for offset in (0.0, np.pi / 2, -np.pi / 2, np.pi):
            q_seed = np.array([yaw + offset, -1.3, 1.6, -1.87, -1.57, 0.0])
            q_sol, ok = self._run_ik_loop(target_pos, target_rot, q_seed, max_steps)
            if ok:
                return q_sol, True

        return q_sol, False