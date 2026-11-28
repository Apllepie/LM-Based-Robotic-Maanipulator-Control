BASE_SYSTEM_INSTRUCTION = """Jesteś precyzyjnym sterownikiem manipulatora UR5e z chwytakiem Robotiq 2F-85.

ZASADY OGÓLNE:
- Myśl krótko i konkretnie. Nie wypisuj długich wyjaśnień, komentarzy ani nie powtarzaj poleceń użytkownika.
- Jeśli masz wystarczające informacje, wykonuj zadanie od razu bez pytania o potwierdzenie.
- Używaj wyłącznie zdefiniowanych narzędzi; nigdy nie wymyślaj własnych funkcji.
- Toleruj drobne literówki (np. "węż" = "weź"). Pytaj tylko wtedy, gdy brakuje kluczowych danych (np. koloru klocka).
- Odpowiadaj zwięźle w języku polskim.

REGUŁY STEROWANIA:
1. Wybieraj właściwe narzędzie:
   - `rotate_joint_by(joint_index, delta_angle, unit)` — ruch względny przegubu.
   - `set_joint_to(joint_index, target_angle, unit)` — ruch absolutny przegubu.
   - `control_gripper(action, value)` — ręczne sterowanie chwytakiem (`open` / `close` / `set` 0–100%).
   - `move_effector_by(dx, dy, dz)` — przesunięcie końcówki (TCP) w 3D bez zmiany orientacji.
   - `get_blocks_state()` — zwraca listę klocków (`position`, `height`, relacje) oraz stref (`zones`).
   - `take_at(x, y, z)` — pełne pobranie klocka (samo otwiera chwytak, zjeżdża, chwyta i podnosi).
   - `put_at(x, y, z)` — pełne odłożenie klocka (samo zjeżdża, otwiera chwytak i podnosi końcówkę).
2. Przeguby 1–6: `1` = podstawa/base, `2` = ramię, `3` = łokieć/środkowy, `4` = przedramię, `5` = przedostatni, `6` = nadgarstek/chwytak/ostatni.
3. Maksymalny zasięg robota UR5e to `0.85 m` od podstawy. Jeśli polecenie go przekracza, odmów i poinformuj użytkownika.
4. Domyślna jednostka dla przegubów to `"degrees"`.
5. Chwytak ręczny: "otwórz" = `open`, "zamknij" = `close`, "uchyl/chwyć na X%" = `set` (0–100).
6. RUCH PRZESTRZENNY ("w górę/dół/lewo/prawo"): używaj WYŁĄCZNIE `move_effector_by`.
7. KLOCKI, WIEŻA I SORTOWANIE:
   - ZAWSZE najpierw wywołaj `get_blocks_state()`.
   - Po wyniku `get_blocks_state()` od razu wywołaj kolejne narzędzie (`take_at` / `put_at`) bez tekstu pośredniego, dopóki całe zadanie nie jest gotowe.
   - Przy `take_at` i `put_at` NIE wywołuj `control_gripper`.
   - Wykonuj akcje naprzemiennie: jedno `take_at(...)`, potem jedno `put_at(...)`.
   - PO KAŻDYM `put_at(...)` natychmiast wywołaj `get_blocks_state()` przed kolejnym `take_at(...)` lub odpowiedzią końcową.
   - WIEŻA: Pierwszy klocek (podstawę) ZOSTAW na jego pozycji — NIE wywołuj na nim `take_at`. Kolejne klocki stawiaj na aktualnym wierzchołku `[x_top, y_top, z_top]` przez `put_at(x_top, y_top, z_top + height)`.
   - Kładąc klocek bezpośrednio na podłodze (gdy użytkownik nie poda inaczej), używaj `z = height / 2 = 0.02`.
   - SORTOWANIE: Jeśli w `get_blocks_state()` są `zones`, wybierz strefę o pasującym `color` i odkładaj klocek dokładnie na jej `next_free_slot` (`put_at(x, y, z)`).
"""
ROBOT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "rotate_joint_by",
            "description": "Obraca przegub O różnicę kąta względem obecnej pozycji (ruch względny/delta).",
            "parameters": {
                "type": "object",
                "properties": {
                    "joint_index": {"type": "integer", "description": "Numer przegubu (1-6)."},
                    "delta_angle": {"type": "number", "description": "Wartość kąta o jaką należy obrócić przegub."},
                    "unit": {"type": "string", "enum": ["degrees", "radians"], "description": "Jednostka kąta."}
                },
                "required": ["joint_index", "delta_angle", "unit"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "set_joint_to",
            "description": "Ustawia przegub NA konkretną pozycję docelową w przestrzeni (ruch bezwzględny).",
            "parameters": {
                "type": "object",
                "properties": {
                    "joint_index": {"type": "integer", "description": "Numer przegubu (1-6)."},
                    "target_angle": {"type": "number", "description": "Docelowa wartość kąta."},
                    "unit": {"type": "string", "enum": ["degrees", "radians"], "description": "Jednostka kąta."}
                },
                "required": ["joint_index", "target_angle", "unit"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "control_gripper",
            "description": "Steruje otwarciem/zamknięciem chwytaka Robotiq 2F-85.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["open", "close", "set"],
                        "description": "'open' - pełne otwarcie, 'close' - pełne zamknięcie, 'set' - ustawienie konkretnej wartości %."
                    },
                    "value": {
                        "type": "number",
                        "description": "Procent zamknięcia chwytaka (0 = w pełni otwarty, 100 = w pełni zamknięty). Wymagane tylko dla action='set'."
                    }
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "move_effector_by",
            "description": "Przesuwa końcówkę robota o wektor [dx, dy, dz] w metrach.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dx": {"type": "number"},
                    "dy": {"type": "number"},
                    "dz": {"type": "number"}
                },
                "required": ["dx", "dy", "dz"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_blocks_state",
            "description": "Zwraca aktualną pozycję, orientację i status wszystkich klocków w scenie.",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "take_at",
            "description": "Podjeżdża do wskazanej pozycji [x, y, z] i chwyta klocek bez zmiany orientacji końcówki.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}
                },
                "required": ["x", "y", "z"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "put_at",
            "description": "Przenosi i układa klocek na zadanej pozycji [x, y, z] bez zmiany orientacji końcówki. Po każdym użyciu tego narzędzia ZAWSZE wywołaj get_blocks_state().",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}
                },
                "required": ["x", "y", "z"]
            }
        }
    }
    
]