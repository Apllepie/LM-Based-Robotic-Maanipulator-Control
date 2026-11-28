import argparse
import threading
import time
import mujoco.viewer

from robot_env import RobotEnv
from scenes import list_scenes
from zmq_server import run_zmq_server


def parse_args():
    parser = argparse.ArgumentParser(description="Symulacja UR5e + Robotiq 2F-85 w MuJoCo")
    parser.add_argument(
        "--scene",
        type=str,
        default="default",
        choices=list_scenes(),
        help=f"Scena do uruchomienia (dostępne: {', '.join(list_scenes())})",
    )
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    env = RobotEnv(scene_name=args.scene)

    server_thread = threading.Thread(target=run_zmq_server, args=(env,), daemon=True)
    server_thread.start()

    render_interval = 1.0 / 60.0
    last_render = 0.0

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            dt = env.model.opt.timestep
            now = time.time()

            env.step()
            if now - last_render >= render_interval:
                with env.lock:
                    viewer.sync()
                last_render = now

            elapsed = time.time() - step_start
            if elapsed < dt:
                time.sleep(dt - elapsed)


if __name__ == "__main__":
    main()