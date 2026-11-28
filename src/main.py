import argparse
import json
from pathlib import Path
import time
import threading
import numpy as np
import zmq

import mujoco
import mujoco.viewer

from kinematics import DifferentialIK
import robots.gripper_connection as gripper_connection
from block import Block
from scenes import list_scenes

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROBOT_PATH = PROJECT_DIR / "models" / "universal_robots_ur5e" / "scene.xml"
GRIPPER_PATH = PROJECT_DIR / "models" / "robotiq_2f85" / "2f85.xml"

ZMQ_ADDRESS = "tcp://*:5555"

MAX_JOINT_VELOCITY = 1.5
MAX_GRIPPER_VELOCITY = 255.0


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


ARGS = parse_args()
model, data = gripper_connection.create_robot(ROBOT_PATH, GRIPPER_PATH, scene_name=ARGS.scene)

gripper_actuator_id = gripper_connection.get_gripper_actuator_id(model)
ctrl_range = model.actuator_ctrlrange[gripper_actuator_id]
GRIPPER_MIN_CTRL, GRIPPER_MAX_CTRL = float(ctrl_range[0]), float(ctrl_range[1])

q_home = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
data.qpos[:6] = q_home
data.ctrl[:6] = q_home
data.ctrl[gripper_actuator_id] = GRIPPER_MIN_CTRL
mujoco.mj_forward(model, data)

_init_ik = DifferentialIK(model, data)
HOME_ROT = data.site_xmat[_init_ik.site_id].reshape(3, 3).copy()

q_target = q_home.copy()
gripper_target = GRIPPER_MIN_CTRL
lock = threading.Lock()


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


def wait_for_arm(timeout: float = 8.0, ctrl_tol: float = 1e-3, pos_tol: float = 0.04, vel_tol: float = 0.03) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        with lock:
            ctrl_err = np.linalg.norm(data.ctrl[:6] - q_target)
            pos_err = np.linalg.norm(data.qpos[:6] - q_target)
            vel_norm = np.linalg.norm(data.qvel[:6])
        if ctrl_err < ctrl_tol and pos_err < pos_tol and vel_norm < vel_tol:
            time.sleep(0.1)
            return True
        time.sleep(0.02)
    return False


def set_gripper_and_wait(target_ctrl: float, timeout: float = 3.0):
    global gripper_target
    with lock:
        gripper_target = float(target_ctrl)

    start = time.time()
    while time.time() - start < timeout:
        with lock:
            curr = data.ctrl[gripper_actuator_id]
        if abs(curr - target_ctrl) < 1.0:
            time.sleep(0.35)  # czas na domknięcie/rozluźnienie szczęk w fizyce
            return
        time.sleep(0.02)


def move_to_pose(ik: DifferentialIK, target_pos: np.ndarray, target_rot: np.ndarray) -> bool:
    global q_target
    with lock:
        q_start = data.qpos[:6].copy()

    q_sol, success = ik.solve_ik_6d(target_pos, target_rot, q_start, max_steps=250)
    if not success:
        return False

    with lock:
        q_target = q_sol.copy()

    ok = wait_for_arm()
    if not ok:
        with lock:
            q_target = data.qpos[:6].copy()
    return ok


def zmq_server_thread():
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind(ZMQ_ADDRESS)
    print(f"[MuJoCo 0MQ Server] Nasłuchiwanie na {ZMQ_ADDRESS}...")

    ik_data = mujoco.MjData(model)
    ik = DifferentialIK(model, ik_data)

    global gripper_target, q_target

    while True:
        try:
            payload = socket.recv_json()
            cmd_type = payload.get("type", "joint")

            if cmd_type == "joint":
                joint_idx = payload.get("joint_index")
                val = payload.get("angle_value")
                unit = payload.get("unit", "degrees")
                mode = payload.get("mode", "relative")

                if joint_idx is not None and 1 <= joint_idx <= 6:
                    angle_rad = np.radians(val) if unit == "degrees" else float(val)
                    idx = joint_idx - 1
                    with lock:
                        if mode == "relative":
                            q_target[idx] += angle_rad
                        else:
                            q_target[idx] = angle_rad
                        target_val = q_target[idx]
                    wait_for_arm()
                    mode_str = "względnie o" if mode == "relative" else "bezwzględnie na"
                    msg = f"Przegub {joint_idx} zmieniony {mode_str} {val} {unit} (Cel: {np.degrees(target_val):.1f}°)."
                    socket.send_json({"status": "ok", "message": msg})
                else:
                    socket.send_json({"status": "error", "message": f"Nieprawidłowy numer przegubu: {joint_idx}"})

            elif cmd_type == "gripper":
                action = payload.get("action")
                val = payload.get("value", 0.0)
                if action == "open":
                    set_gripper_and_wait(GRIPPER_MIN_CTRL)
                    status_msg = "Chwytak otwarty."
                elif action == "close":
                    set_gripper_and_wait(GRIPPER_MAX_CTRL)
                    status_msg = "Chwytak zamknięty."
                elif action == "set":
                    pct = np.clip(val, 0.0, 100.0) / 100.0
                    target = GRIPPER_MIN_CTRL + pct * (GRIPPER_MAX_CTRL - GRIPPER_MIN_CTRL)
                    set_gripper_and_wait(target)
                    status_msg = f"Ustawiono otwarcie chwytaka na {val}%."
                else:
                    status_msg = f"Nieznana akcja chwytaka: {action}"
                socket.send_json({"status": "ok", "message": status_msg})

            elif cmd_type == "effector":
                dx = float(payload.get("dx", 0))
                dy = float(payload.get("dy", 0))
                dz = float(payload.get("dz", 0))
                with lock:
                    current_pos = data.site_xpos[ik.site_id].copy()
                    current_rot = data.site_xmat[ik.site_id].reshape(3, 3).copy()

                if move_to_pose(ik, current_pos + np.array([dx, dy, dz]), current_rot):
                    socket.send_json({"status": "ok", "message": f"Przesunięto efektor o [{dx}, {dy}, {dz}] m"})
                else:
                    socket.send_json({"status": "error", "message": "Pozycja poza zasięgiem robota lub osobliwość."})

            elif cmd_type == "get_blocks_state":
                with lock:
                    blocks_data = get_all_blocks_status(model, data)
                socket.send_json({"status": "ok", "message": json.dumps(blocks_data, ensure_ascii=False)})

            elif cmd_type == "take_at":
                x, y, z = float(payload.get("x", 0)), float(payload.get("y", 0)), float(payload.get("z", 0))
                z_grasp = max(z + 0.01, 0.028)

                set_gripper_and_wait(GRIPPER_MIN_CTRL)
                if not move_to_pose(ik, np.array([x, y, z_grasp + 0.12]), HOME_ROT):
                    socket.send_json({"status": "error", "message": f"Nie udało się dojechać nad klocek [{x}, {y}, {z}]."})
                    continue

                if not move_to_pose(ik, np.array([x, y, z_grasp]), HOME_ROT):
                    socket.send_json({"status": "error", "message": f"Nie udało się opuścić chwytaka do klocka [{x}, {y}, {z}]."})
                    continue

                set_gripper_and_wait(GRIPPER_MAX_CTRL)
                move_to_pose(ik, np.array([x, y, z_grasp + 0.15]), HOME_ROT)
                socket.send_json({"status": "ok", "message": f"Pobrano klocek z pozycji [{x}, {y}, {z}] i podniesiono."})

            elif cmd_type == "put_at":
                x, y, z = float(payload.get("x", 0)), float(payload.get("y", 0)), float(payload.get("z", 0))
                z_place = max(z + 0.01, 0.028) + 0.002

                if not move_to_pose(ik, np.array([x, y, z_place + 0.12]), HOME_ROT):
                    socket.send_json({"status": "error", "message": f"Nie udało się dojechać nad miejsce odłożenia [{x}, {y}, {z}]."})
                    continue

                if not move_to_pose(ik, np.array([x, y, z_place]), HOME_ROT):
                    socket.send_json({"status": "error", "message": f"Nie udało się opuścić klocka na pozycję [{x}, {y}, {z}]."})
                    continue

                set_gripper_and_wait(GRIPPER_MIN_CTRL)
                move_to_pose(ik, np.array([x, y, z_place + 0.15]), HOME_ROT)
                socket.send_json({"status": "ok", "message": f"Odłożono klocek na pozycji [{x}, {y}, {z}] i podniesiono końcówkę."})

                set_gripper_and_wait(GRIPPER_MIN_CTRL)
                move_to_pose(ik, np.array([x, y, z + 0.15]), HOME_ROT)
                socket.send_json({"status": "ok", "message": f"Odłożono klocek na pozycji [{x}, {y}, {z}] i podniesiono końcówkę."})
        except Exception as e:
            try:
                socket.send_json({"status": "error", "message": f"Błąd serwera: {e}"})
            except Exception:
                pass


def main():
    server_thread = threading.Thread(target=zmq_server_thread, daemon=True)
    server_thread.start()

    render_interval = 1.0 / 60.0
    last_render = 0.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep
            now = time.time()

            with lock:
                arm_diff = q_target - data.ctrl[:6]
                max_arm_step = MAX_JOINT_VELOCITY * dt
                data.ctrl[:6] += np.clip(arm_diff, -max_arm_step, max_arm_step)

                g_diff = gripper_target - data.ctrl[gripper_actuator_id]
                max_g_step = MAX_GRIPPER_VELOCITY * dt
                data.ctrl[gripper_actuator_id] += np.clip(g_diff, -max_g_step, max_g_step)

                mujoco.mj_step(model, data)

                if now - last_render >= render_interval:
                    viewer.sync()
                    last_render = now

            elapsed = time.time() - step_start
            if elapsed < dt:
                time.sleep(dt - elapsed)


if __name__ == "__main__":
    main()