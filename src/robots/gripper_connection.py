import mujoco
from scenes import apply_scene


def create_robot(robot_path, gripper_path, scene_name: str = "default"):
    robot = mujoco.MjSpec.from_file(str(robot_path))
    gripper = mujoco.MjSpec.from_file(str(gripper_path))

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
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        "gripper_fingers_actuator",
    )
    print(f"Załadowano scenę '{scene_name}'. Gripper actuator ID: {gripper_id}")

    return model, data


def get_gripper_actuator_id(model):
    return mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        "gripper_fingers_actuator",
    )