import numpy as np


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