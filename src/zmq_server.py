import json
import zmq

from config import ZMQ_BIND_ADDRESS
from robot_env import RobotEnv


def handle_command(env: RobotEnv, payload: dict) -> dict:
    cmd_type = payload.get("type", "joint")

    if cmd_type == "joint":
        ok, msg = env.control_joint(
            joint_idx=payload.get("joint_index"),
            val=payload.get("angle_value"),
            unit=payload.get("unit", "degrees"),
            mode=payload.get("mode", "relative"),
        )
    elif cmd_type == "gripper":
        ok, msg = env.control_gripper(
            action=payload.get("action"),
            value=payload.get("value", 0.0),
        )
    elif cmd_type == "effector":
        ok, msg = env.move_effector_by(
            dx=float(payload.get("dx", 0)),
            dy=float(payload.get("dy", 0)),
            dz=float(payload.get("dz", 0)),
        )
    elif cmd_type == "get_blocks_state":
        blocks_data = env.get_blocks_state()
        return {"status": "ok", "message": json.dumps(blocks_data, ensure_ascii=False)}
    elif cmd_type == "take_at":
        ok, msg = env.take_at(
            x=float(payload.get("x", 0)),
            y=float(payload.get("y", 0)),
            z=float(payload.get("z", 0)),
        )
    elif cmd_type == "put_at":
        ok, msg = env.put_at(
            x=float(payload.get("x", 0)),
            y=float(payload.get("y", 0)),
            z=float(payload.get("z", 0)),
        )
    else:
        return {"status": "error", "message": f"Nieznany typ komendy: {cmd_type}"}

    return {"status": "ok" if ok else "error", "message": msg}


def run_zmq_server(env: RobotEnv):
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind(ZMQ_BIND_ADDRESS)
    print(f"[MuJoCo 0MQ Server] Nasłuchiwanie na {ZMQ_BIND_ADDRESS}...")

    while True:
        try:
            payload = socket.recv_json()
            reply = handle_command(env, payload)
            socket.send_json(reply)
        except Exception as e:
            try:
                socket.send_json({"status": "error", "message": f"Błąd serwera: {e}"})
            except Exception:
                pass