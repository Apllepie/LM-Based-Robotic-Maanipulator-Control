import mujoco


def _add_block(
    spec: mujoco.MjSpec,
    name: str,
    pos: list[float],
    rgba: list[float],
    half_size: float = 0.02,
    mass: float = 0.05,
):
    body = spec.worldbody.add_body(name=name, pos=pos)
    body.add_freejoint()
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_size, half_size, half_size],
        rgba=rgba,
        mass=mass,
        condim=4,
        friction=[1.5, 0.01, 0.001],
    )


def _add_zone(
    spec: mujoco.MjSpec,
    name: str,
    pos_xy: list[float],
    rgba: list[float],
    half_size_xy: float = 0.11,
):
    """Płaska wizualna strefa na podłodze (bez kolizji)."""
    body = spec.worldbody.add_body(name=name, pos=[pos_xy[0], pos_xy[1], 0.0005])
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_size_xy, half_size_xy, 0.0005],
        rgba=rgba,
        contype=0,
        conaffinity=0,
    )


def build_default_scene(spec: mujoco.MjSpec):
    blocks = [
        ("block_red",    [0.4,  0.1, 0.02], [1.0, 0.0, 0.0, 1.0]),
        ("block_blue",   [0.4, -0.1, 0.02], [0.0, 0.0, 1.0, 1.0]),
        ("block_green",  [0.4, -0.2, 0.02], [0.0, 1.0, 0.0, 1.0]),
        ("block_purple", [0.4, -0.4, 0.02], [0.5, 0.0, 0.5, 1.0]),
    ]
    for name, pos, rgba in blocks:
        _add_block(spec, name, pos, rgba)


def build_sorting_scene(spec: mujoco.MjSpec):
    red_rgba = [1.0, 0.0, 0.0, 1.0]
    blue_rgba = [0.0, 0.0, 1.0, 1.0]

    # Strefy docelowe po lewej (red) i prawej (blue) stronie robota
    _add_zone(spec, "zone_red",  [0.38,  0.40], [1.0, 0.1, 0.1, 0.35])
    _add_zone(spec, "zone_blue", [0.38, -0.40], [0.1, 0.1, 1.0, 0.35])

    # 10 przemieszanych klocków (5 red, 5 blue), odstęp min. 0.14 m, zasięg 0.28..0.58 m
    layout = [
        ("red",  [0.28, -0.14, 0.02]),
        ("blue", [0.28,  0.00, 0.02]),
        ("red",  [0.28,  0.14, 0.02]),
        ("blue", [0.42, -0.21, 0.02]),
        ("red",  [0.42, -0.07, 0.02]),
        ("blue", [0.42,  0.07, 0.02]),
        ("red",  [0.42,  0.21, 0.02]),
        ("blue", [0.56, -0.14, 0.02]),
        ("red",  [0.56,  0.00, 0.02]),
        ("blue", [0.56,  0.14, 0.02]),
    ]

    counts = {"red": 0, "blue": 0}
    for color, pos in layout:
        counts[color] += 1
        rgba = red_rgba if color == "red" else blue_rgba
        _add_block(spec, f"block_{color}_{counts[color]}", pos, rgba)


SCENES = {
    "default": build_default_scene,
    "sorting": build_sorting_scene,
}


def list_scenes() -> list[str]:
    return list(SCENES.keys())


def apply_scene(spec: mujoco.MjSpec, scene_name: str):
    if scene_name not in SCENES:
        available = ", ".join(list_scenes())
        raise ValueError(f"Nieznana scena '{scene_name}'. Dostępne sceny: {available}")
    SCENES[scene_name](spec)