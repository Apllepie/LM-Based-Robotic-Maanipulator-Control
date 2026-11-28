import numpy as np
import mujoco


class Block:
    """Reprezentuje klocek w symulacji fizycznej."""
    def __init__(self, name: str, position: np.ndarray, orientation: np.ndarray, color: str = "red", height: float = 0.04):
        self.name = name
        self.position = np.array(position)
        self.orientation = np.array(orientation)
        self.color = color
        self.height = float(height)
        self.is_near_others = False
        self.is_stacked_on = None
        self.has_block_on_top = None

    def update_state(self, all_blocks: list, threshold: float = 0.06):
        """Aktualizuje stan klocka na podstawie odległości do innych obiektów."""
        self.is_near_others = False
        self.is_stacked_on = None
        self.has_block_on_top = None

        for other in all_blocks:
            if other.name == self.name:
                continue

            distance = np.linalg.norm(self.position - other.position)
            if distance < threshold:
                self.is_near_others = True

            dz = self.position[2] - other.position[2]
            d_xy = np.linalg.norm(self.position[:2] - other.position[:2])

            if 0.025 < dz < 0.055 and d_xy < 0.025:
                self.is_stacked_on = other.name
            elif 0.025 < -dz < 0.055 and d_xy < 0.025:
                self.has_block_on_top = other.name

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "color": self.color,
            "position": [round(float(v), 4) for v in self.position],
            "height": self.height,
            "is_near_others": self.is_near_others,
            "is_stacked_on": self.is_stacked_on,
            "has_block_on_top": self.has_block_on_top,
        }

def get_all_blocks_status(model, data):
    blocks = []
    zones = []

    for i in range(model.nbody):
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if not body_name:
            continue

        lower_name = body_name.lower()
        if "block" in lower_name or "box" in lower_name:
            pos = data.xpos[i].copy()
            rot = data.xmat[i].reshape(3, 3).copy()
            raw = lower_name.replace("block_", "").replace("box_", "")
            color = raw.split("_")[0]
            blocks.append(Block(name=body_name, position=pos, orientation=rot, color=color, height=0.04))
        elif lower_name.startswith("zone_"):
            pos = data.xpos[i].copy()
            color = lower_name.replace("zone_", "").split("_")[0]
            zones.append({
                "name": body_name,
                "color": color,
                "position": [round(float(pos[0]), 4), round(float(pos[1]), 4), 0.0],
            })

    for b in blocks:
        b.update_state(blocks)

    for z in zones:
        zx, zy = z["position"][0], z["position"][1]
        candidate_slots = [
            [round(zx, 4), round(zy, 4), 0.02],
            [round(zx - 0.065, 4), round(zy - 0.065, 4), 0.02],
            [round(zx + 0.065, 4), round(zy - 0.065, 4), 0.02],
            [round(zx - 0.065, 4), round(zy + 0.065, 4), 0.02],
            [round(zx + 0.065, 4), round(zy + 0.065, 4), 0.02],
        ]
        free_slot = None
        for sx, sy, sz in candidate_slots:
            occupied = any(
                np.hypot(b.position[0] - sx, b.position[1] - sy) < 0.05 and b.position[2] < 0.05
                for b in blocks
            )
            if not occupied:
                free_slot = [sx, sy, sz]
                break

        if free_slot is None:
            in_zone = [b for b in blocks if np.hypot(b.position[0] - zx, b.position[1] - zy) < 0.12]
            if in_zone:
                top_b = max(in_zone, key=lambda b: b.position[2])
                free_slot = [
                    round(float(top_b.position[0]), 4),
                    round(float(top_b.position[1]), 4),
                    round(float(top_b.position[2]) + 0.04, 4),
                ]
            else:
                free_slot = [round(zx, 4), round(zy, 4), 0.02]

        z["next_free_slot"] = free_slot

    result = {"blocks": [b.to_dict() for b in blocks]}
    if zones:
        result["zones"] = zones
    return result