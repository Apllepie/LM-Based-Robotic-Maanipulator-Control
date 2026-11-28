import json
import os
import re
import sys
import zmq
from ollama import Client

try:
    from prompts import BASE_SYSTEM_INSTRUCTION, ROBOT_TOOLS
except ImportError:
    from SLM.prompts import BASE_SYSTEM_INSTRUCTION, ROBOT_TOOLS

MODEL_NAME = "qwen3.5:4b"
OLLAMA_HOST = "http://172.22.144.1:11434"
HISTORY_FILE = "chat_history.json"
TEMPERATURE = 0.2
TOP_P = None
TOP_K = None
THINKING = True # Jeśli True, model będzie "myślał" dłużej, generując bardziej przemyślane odpowiedzi.
NUM_PREDICT = 4096
NUM_CTX = 16384
MAX_CONTEXT_MESSAGES = 120
MAX_TOOL_STEPS = 45

ZMQ_ADDRESS = "tcp://127.0.0.1:5555"
ZMQ_TIMEOUT_MS = 30000  # 25 s: wystarczająco długo dla pełnego take_at / put_at

zmq_context = zmq.Context()


def sanitize_surrogates(data):
    if isinstance(data, str):
        return re.sub(r"[\ud800-\udfff]", "", data)
    elif isinstance(data, dict):
        return {k: sanitize_surrogates(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [sanitize_surrogates(item) for item in data]
    return data


def send_to_mujoco_simulation(payload: dict) -> str:
    """Wysyła ramkę JSON przez gniazdo ZeroMQ REQ."""
    socket = zmq_context.socket(zmq.REQ)
    socket.setsockopt(zmq.RCVTIMEO, ZMQ_TIMEOUT_MS)
    socket.setsockopt(zmq.SNDTIMEO, 5000)

    try:
        socket.connect(ZMQ_ADDRESS)
        socket.send_json(payload)
        response = socket.recv_json()
        return response.get("message", "Wykonano.")
    except zmq.Again:
        return "[!] Błąd 0MQ: Timeout. Upewnij się, że symulacja `python3 src/main.py` jest uruchomiona."
    except Exception as e:
        return f"[!] Błąd komunikacji 0MQ: {e}"
    finally:
        socket.close()


def build_payload(fn_name: str, args: dict) -> dict | None:
    if fn_name == "rotate_joint_by":
        return {
            "type": "joint",
            "joint_index": args.get("joint_index"),
            "angle_value": args.get("delta_angle"),
            "unit": args.get("unit", "degrees"),
            "mode": "relative",
        }
    elif fn_name == "set_joint_to":
        return {
            "type": "joint",
            "joint_index": args.get("joint_index"),
            "angle_value": args.get("target_angle"),
            "unit": args.get("unit", "degrees"),
            "mode": "absolute",
        }
    elif fn_name == "control_gripper":
        return {
            "type": "gripper",
            "action": args.get("action"),
            "value": args.get("value", 0.0),
        }
    elif fn_name == "move_effector_by":
        return {
            "type": "effector",
            "dx": args.get("dx"),
            "dy": args.get("dy"),
            "dz": args.get("dz"),
        }
    elif fn_name == "get_blocks_state":
        return {"type": "get_blocks_state"}
    elif fn_name == "take_at":
        return {
            "type": "take_at",
            "x": args.get("x"),
            "y": args.get("y"),
            "z": args.get("z"),
        }
    elif fn_name == "put_at":
        return {
            "type": "put_at",
            "x": args.get("x"),
            "y": args.get("y"),
            "z": args.get("z"),
        }
    return None


class ChatBot:
    def __init__(self, host: str, model: str, history_file: str):
        self.client = Client(host=host)
        self.model = model
        self.history_file = history_file
        self.history = self.load_history()

    def load_history(self) -> list:
        if os.path.exists(self.history_file) and os.path.getsize(self.history_file) > 0:
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return sanitize_surrogates(data)
            except Exception as e:
                print(f"[!] Błąd wczytywania historii: {e}")
        return []

    def save_history(self):
        try:
            clean_history = sanitize_surrogates(self.history)
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(clean_history, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[!] Błąd zapisu historii: {e}")

    def get_messages_for_model(self) -> list:
        recent_history = (
            self.history[-MAX_CONTEXT_MESSAGES:]
            if len(self.history) > MAX_CONTEXT_MESSAGES
            else list(self.history)
        )
        # Nie ucinaj historii w połowie odpowiedzi narzędzia (osierocona rola "tool")
        while recent_history and recent_history[0].get("role") == "tool":
            recent_history.pop(0)

        messages = [{"role": "system", "content": BASE_SYSTEM_INSTRUCTION}] + recent_history
        return sanitize_surrogates(messages)

    def ask(self, user_input: str):
        clean_input = sanitize_surrogates(user_input)
        self.history.append({"role": "user", "content": clean_input})

        pending_state_check = False
        nudged_after_put = False
        used_tools = False
        continuation_nudges = 0
        nudge_continue = False

        mid_task_markers = (
            "teraz pobier", "teraz bior", "teraz przen", "teraz układ",
            "teraz odkład", "teraz stawiam", "kolejny klocek", "następny klocek",
        )

        try:
            for _ in range(MAX_TOOL_STEPS):
                messages_to_send = self.get_messages_for_model()
                if nudged_after_put:
                    messages_to_send.append({
                        "role": "user",
                        "content": "ZANIM odpowiesz użytkownikowi, wywołaj teraz get_blocks_state(), aby zweryfikować stan sceny po ostatnim put_at().",
                    })
                elif nudge_continue:
                    messages_to_send.append({
                        "role": "user",
                        "content": "Kontynuuj wykonywanie zadania — wywołaj teraz kolejne narzędzie (tool_call), dopóki całość nie będzie ukończona.",
                    })
                    nudge_continue = False

                response = self.client.chat(
                    model=self.model,
                    messages=messages_to_send,
                    tools=ROBOT_TOOLS,
                    think=THINKING,
                    options={
                        "temperature": TEMPERATURE,
                        "top_p": TOP_P,
                        "top_k": TOP_K,
                        "num_predict": NUM_PREDICT,
                        "num_ctx": NUM_CTX,
                    },
                )

                msg = response.get("message", {})
                if hasattr(msg, "model_dump"):
                    msg_dict = msg.model_dump()
                elif hasattr(msg, "__dict__"):
                    msg_dict = dict(msg)
                else:
                    msg_dict = msg

                msg_dict = sanitize_surrogates(msg_dict)
                thinking = (msg_dict.get("thinking") or "").strip()
                tool_calls = msg_dict.get("tool_calls") or []
                content = (msg_dict.get("content") or "").strip()

                if thinking:
                    print(f"\n[MYŚLENIE] {thinking}\n")

                if tool_calls:
                    nudged_after_put = False
                    used_tools = True
                    self.history.append(msg_dict)

                    for call in tool_calls:
                        fn_name = call.get("function", {}).get("name")
                        args = call.get("function", {}).get("arguments", {})

                        if fn_name == "take_at" and pending_state_check:
                            res_msg = (
                                "[!] Zasada bezpieczeństwa: po put_at() musisz najpierw wywołać "
                                "get_blocks_state(), aby sprawdzić aktualny stan sceny przed kolejnym take_at()."
                            )
                            print(f"\n[GUARDRAIL] -> {res_msg}\n")
                            self.history.append({"role": "tool", "content": res_msg})
                            continue

                        payload = build_payload(fn_name, args)
                        if payload is None:
                            continue

                        res_msg = send_to_mujoco_simulation(payload)
                        print(f"\n[AKCJA ROBOTA] -> {res_msg}\n")
                        self.history.append({"role": "tool", "content": res_msg})

                        if fn_name == "put_at":
                            pending_state_check = True
                        elif fn_name == "get_blocks_state":
                            pending_state_check = False

                    self.save_history()
                    continue

                if pending_state_check and not nudged_after_put:
                    nudged_after_put = True
                    continue

                # Gdy model 4B z think=True zwróci puste content/tool_calls lub przerwie narracją w połowie zadania
                if continuation_nudges < 3 and (
                    (not content and thinking)
                    or (content and used_tools and any(m in content.lower() for m in mid_task_markers))
                ):
                    continuation_nudges += 1
                    nudge_continue = True
                    continue

                if content:
                    print(f"\nAsystent: {content}\n")
                    self.history.append({"role": "assistant", "content": content})
                    self.save_history()
                break
            else:
                print("\n[!] Osiągnięto limit kroków (MAX_TOOL_STEPS).\n")

        except Exception as e:
            print(f"\n[!] Błąd komunikacji z Ollamą: {e}")
            if self.history and self.history[-1]["role"] == "user":
                self.history.pop()


def main():
    bot = ChatBot(host=OLLAMA_HOST, model=MODEL_NAME, history_file=HISTORY_FILE)
    print(f"=== Sterownik CzatBot ZMQ ({MODEL_NAME}) ===")
    print(f"Załadowano wiadomości z historii: {len(bot.history)}")
    print(f"Połączenie ZMQ: {ZMQ_ADDRESS}\n")

    while True:
        try:
            user_input = input("Ty: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                break
            if user_input.lower() == "clear":
                bot.history = []
                bot.save_history()
                print("[i] Pamięć czatu wyczyszczona.\n")
                continue

            bot.ask(user_input)

        except KeyboardInterrupt:
            sys.exit(0)


if __name__ == "__main__":
    main()