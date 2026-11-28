from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROBOT_PATH = PROJECT_DIR / "models" / "universal_robots_ur5e" / "scene.xml"
GRIPPER_PATH = PROJECT_DIR / "models" / "robotiq_2f85" / "2f85.xml"

# ZeroMQ
ZMQ_BIND_ADDRESS = "tcp://*:5555"
ZMQ_CONNECT_ADDRESS = "tcp://127.0.0.1:5555"
ZMQ_TIMEOUT_MS = 30000

# Robot / Simulation
Q_HOME = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]
MAX_JOINT_VELOCITY = 1.5
MAX_GRIPPER_VELOCITY = 255.0

# Ollama / SLM
MODEL_NAME = "qwen3.5:4b"
OLLAMA_HOST = "http://172.22.144.1:11434"
HISTORY_FILE = "chat_history.json"
TEMPERATURE = 0.2
TOP_P = None
TOP_K = None
THINKING = True
NUM_PREDICT = 4096
NUM_CTX = 16384
MAX_CONTEXT_MESSAGES = 120
MAX_TOOL_STEPS = 45