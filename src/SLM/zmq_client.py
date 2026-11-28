import zmq
from config import ZMQ_CONNECT_ADDRESS, ZMQ_TIMEOUT_MS


class ZmqRobotClient:
    """Klient ZeroMQ REQ z automatycznym resetem gniazda przy błędzie/timeoucie."""

    def __init__(self, address: str = ZMQ_CONNECT_ADDRESS, timeout_ms: int = ZMQ_TIMEOUT_MS):
        self.address = address
        self.timeout_ms = timeout_ms
        self.context = zmq.Context()
        self._socket = None

    def _get_socket(self):
        if self._socket is None:
            sock = self.context.socket(zmq.REQ)
            sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            sock.setsockopt(zmq.SNDTIMEO, 5000)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(self.address)
            self._socket = sock
        return self._socket

    def _reset_socket(self):
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def send(self, payload: dict) -> str:
        try:
            sock = self._get_socket()
            sock.send_json(payload)
            response = sock.recv_json()
            return response.get("message", "Wykonano.")
        except zmq.Again:
            self._reset_socket()
            return "[!] Błąd 0MQ: Timeout. Upewnij się, że symulacja `python3 src/main.py` jest uruchomiona."
        except Exception as e:
            self._reset_socket()
            return f"[!] Błąd komunikacji 0MQ: {e}"


def build_payload(fn_name: str, args: dict) -> dict | None:
    if fn_name == "rotate_joint_by":
        return {
            "type": "joint",
            "joint_index": args.get("joint_index"),
            "angle_value": args.get("delta_angle"),
            "unit": args.get("unit", "degrees"),
            "mode": "relative",
        }
    if fn_name == "set_joint_to":
        return {
            "type": "joint",
            "joint_index": args.get("joint_index"),
            "angle_value": args.get("target_angle"),
            "unit": args.get("unit", "degrees"),
            "mode": "absolute",
        }
    if fn_name == "control_gripper":
        return {
            "type": "gripper",
            "action": args.get("action"),
            "value": args.get("value", 0.0),
        }
    if fn_name == "move_effector_by":
        return {
            "type": "effector",
            "dx": args.get("dx"),
            "dy": args.get("dy"),
            "dz": args.get("dz"),
        }
    if fn_name == "get_blocks_state":
        return {"type": "get_blocks_state"}
    if fn_name == "take_at":
        return {"type": "take_at", "x": args.get("x"), "y": args.get("y"), "z": args.get("z")}
    if fn_name == "put_at":
        return {"type": "put_at", "x": args.get("x"), "y": args.get("y"), "z": args.get("z")}
    return None