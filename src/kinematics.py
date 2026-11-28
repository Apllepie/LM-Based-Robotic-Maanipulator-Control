import numpy as np
import mujoco


class DifferentialIK:
    """IK różniczkowe 6D (translacja + rotacja) z kontrolą postury i kolizji."""

    def __init__(self, model, data, site_name="gripper_pinch", num_joints=6, damping=0.02):
        self.model = model
        self.data = data
        self.site_name = site_name
        self.num_joints = num_joints
        self.damping = damping

        # Weryfikacja i pobranie ID site'a (obsługa prefiksu gripper_)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id == -1:
            self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")

        # Preferowana postura robocza (elbow-up, chwytak skierowany pionowo w dół)
        self.q_preferred = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])

        # Zbieramy ID ciał ramienia UR5e (od barku do nadgarstka), aby pilnować ich wysokości Z
        self._arm_body_ids = []
        for name in ["shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"]:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid != -1:
                self._arm_body_ids.append(bid)

        # Bufory na macierze Jakobiego translacji (jacp) i rotacji (jacr)
        self._jacp_buf = np.zeros((3, model.nv))
        self._jacr_buf = np.zeros((3, model.nv))

    def get_jacobian_6d(self, data_ref=None) -> np.ndarray:
        """Zwraca macierz Jakobiego 6x6 (translacja + rotacja) dla ramienia."""
        d = data_ref if data_ref is not None else self.data
        mujoco.mj_jacSite(self.model, d, self._jacp_buf, self._jacr_buf, self.site_id)
        return np.vstack([self._jacp_buf[:, :self.num_joints], self._jacr_buf[:, :self.num_joints]])

    def damped_pseudo_inverse(self, J: np.ndarray) -> np.ndarray:
        """Tłumiony odwrotny Jakobian (Levenberg-Marquardt)."""
        m, _ = J.shape
        reg = (self.damping ** 2) * np.eye(m)
        return J.T @ np.linalg.inv(J @ J.T + reg)

    def is_configuration_valid(self, data_ref: mujoco.MjData, min_arm_z: float = 0.08, check_contacts: bool = True) -> bool:
        """
        Sprawdza, czy konfiguracja nie powoduje kolizji ramienia ani opadnięcia
        łokcia/przedramienia poniżej bezpiecznej wysokości nad stołem.
        """
        # 1. Sprawdzenie wysokości Z przegubów/członów ramienia (zapobiega konfiguracji elbow-down)
        for bid in self._arm_body_ids:
            if data_ref.xpos[bid][2] < min_arm_z:
                return False

        # 2. Sprawdzenie kątów typowych dla konfiguracji "elbow-up" UR5e:
        # ramię (q[1]) powinno być uniesione (< -0.15 rad), łokieć (q[2]) zgięty dodatnio (> 0.15 rad)
        q = data_ref.qpos[:self.num_joints]
        if q[1] > -0.15 or q[2] < 0.15:
            return False

        # 3. Sprawdzenie kolizji w MuJoCo dla członów robota (ignorujemy kontakt chwytaka z klockiem na samym dole)
        if check_contacts:
            mujoco.mj_collision(self.model, data_ref)
            for c_idx in range(data_ref.ncon):
                contact = data_ref.contact[c_idx]
                b1 = self.model.geom_bodyid[contact.geom1]
                b2 = self.model.geom_bodyid[contact.geom2]
                if b1 in self._arm_body_ids or b2 in self._arm_body_ids:
                    # Pomijamy kontakt podstawy ze stołem (worldbody = 0)
                    if b1 == 0 or b2 == 0:
                        return False
                    # Jeśli oba ciała to elementy ramienia (samokolizja) lub ramię uderza w klocek
                    return False

        return True

    def _run_ik_from_seed(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_seed: np.ndarray,
        max_steps: int,
        nullspace_gain: float = 0.05,
        qpos_full: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        data_temp = mujoco.MjData(self.model)
        # Zachowaj aktualny stan klocków i chwytaka przy sprawdzaniu kolizji
        data_temp.qpos[:] = qpos_full if qpos_full is not None else self.data.qpos[:]
        q_calc = q_seed.copy()

        # Dopasuj bazowy obrót q_preferred[0] do kierunku celu, aby null-space nie ciągnął bazy do 0
        desired_base = np.arctan2(target_pos[1], target_pos[0])
        q_pref = self.q_preferred.copy()
        q_pref[0] = desired_base

        I6 = np.eye(self.num_joints)

        for _ in range(max_steps):
            data_temp.qpos[:self.num_joints] = q_calc
            mujoco.mj_forward(self.model, data_temp)

            curr_pos = data_temp.site_xpos[self.site_id].copy()
            curr_rot = data_temp.site_xmat[self.site_id].reshape(3, 3).copy()

            err_pos = target_pos - curr_pos
            R_err = 0.5 * (target_rot @ curr_rot.T - curr_rot @ target_rot.T)
            err_rot = np.array([R_err[2, 1], R_err[0, 2], R_err[1, 0]])
            err_6d = np.hstack([err_pos, err_rot])

            if np.linalg.norm(err_pos) < 1e-3 and np.linalg.norm(err_rot) < 1e-2:
                if self.is_configuration_valid(data_temp):
                    return q_calc, True
                return q_calc, False

            J = self.get_jacobian_6d(data_temp)
            J_inv = self.damped_pseudo_inverse(J)

            # Projekcja w przestrzeń zerową (null-space) utrzymująca bezpieczną posturę elbow-up
            null_proj = I6 - J_inv @ J
            dq_null = nullspace_gain * (q_pref - q_calc)

            q_calc += J_inv @ (0.5 * err_6d) + null_proj @ dq_null

            # Ograniczenie do limitów przegubów modelu
            for j in range(self.num_joints):
                if self.model.jnt_limited[j]:
                    lo, hi = self.model.jnt_range[j]
                    q_calc[j] = np.clip(q_calc[j], lo, hi)

        return q_calc, False

    def solve_ik_6d(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        max_steps: int = 250,
        qpos_full: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        """
        Rozwiązuje IK 6D z weryfikacją kolizji i bezpiecznej postury.
        Jeśli start z q_init prowadzi do kolizji lub zablokowania przegubu,
        ponawia próbę z bezpiecznych konfiguracji startowych (elbow-up).
        """
        # 1. Próba z bieżącej pozycji (najkrótszy ruch, jeśli bezpieczny)
        q_sol, ok = self._run_ik_from_seed(
            target_pos, target_rot, q_init, max_steps, qpos_full=qpos_full
        )
        if ok:
            return q_sol, True

        # 2. Fallback: start z naturalnej postury elbow-up skierowanej w stronę celu
        base_yaw = np.arctan2(target_pos[1], target_pos[0])
        seeds = [
            np.array([base_yaw, -1.57, 1.57, -1.57, -1.57, 0.0]),
            np.array([base_yaw, -1.20, 1.80, -2.17, -1.57, 0.0]),
            np.array([base_yaw + np.pi, -1.57, -1.57, 0.0, 1.57, 0.0]),
        ]

        for seed in seeds:
            q_sol, ok = self._run_ik_from_seed(
                target_pos, target_rot, seed, max_steps, qpos_full=qpos_full
            )
            if ok:
                return q_sol, True

        return q_init, False