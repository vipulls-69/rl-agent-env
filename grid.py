"""
grid.py — 7×7 grid environment for the Epistemic Grid Agent.
Objects have visible (color, shape) and hidden (value 1–5) properties.
"""
import random
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List, Set

COLORS = ["red", "blue", "green", "yellow"]
SHAPES = ["circle", "square", "triangle"]
SIZES  = ["small", "medium", "large"]
DIR_DELTAS = {
    "NORTH": (-1, 0),
    "SOUTH": (1, 0),
    "EAST":  (0, 1),
    "WEST":  (0, -1),
}


@dataclass
class GridObject:
    obj_id: str
    color: str
    shape: str
    size: str          # small | medium | large — visible, currently a red herring
    hidden_value: int  # 1–5, never shown to agent directly

    def __str__(self):
        return f"{self.size} {self.color} {self.shape} (object ID: {self.obj_id})"

    def to_dict(self):
        return {
            "obj_id": self.obj_id,
            "color": self.color,
            "shape": self.shape,
            "size":  self.size,
            "hidden_value": self.hidden_value,
        }


class Grid:
    """
    7×7 grid. Tracks agent position, object layout, walls, door state,
    and bonus-object spawn. Regenerated each episode; vault stays fixed.
    """

    SIZE = 7

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)

        self.cells: Dict[Tuple[int, int], Optional[GridObject]] = {}
        self.walls: Set[Tuple[int, int]] = set()
        self.agent_pos: Tuple[int, int] = (3, 3)
        self.door_pos: Tuple[int, int] = (6, 3)   # south edge
        self.door_open: bool = False
        self.bonus_spawned: bool = False
        self._build_room()

    # ------------------------------------------------------------------
    # Room construction
    # ------------------------------------------------------------------

    def _build_room(self):
        """Place interior walls and scatter 9–13 random objects."""
        # Fixed interior walls (never change so agent can learn nav)
        self.walls = {(1, 1), (1, 5), (5, 1), (5, 5), (2, 4)}

        available = [
            (r, c)
            for r in range(self.SIZE)
            for c in range(self.SIZE)
            if (r, c) not in self.walls
            and (r, c) != self.agent_pos
            and (r, c) != self.door_pos
        ]
        random.shuffle(available)

        n_objects = random.randint(9, 13)
        counter: Dict[str, int] = {}

        for pos in available[:n_objects]:
            color = random.choice(COLORS)
            shape = random.choice(SHAPES)
            size  = random.choice(SIZES)
            hidden_value = random.randint(1, 5)
            key = color[0] + shape[0]
            counter[key] = counter.get(key, 0) + 1
            obj_id = f"{key}{counter[key]}"
            self.cells[pos] = GridObject(obj_id, color, shape, size, hidden_value)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def in_bounds(self, pos: Tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.SIZE and 0 <= c < self.SIZE

    def is_passable(self, pos: Tuple[int, int]) -> bool:
        if not self.in_bounds(pos):
            return False
        if pos in self.walls:
            return False
        if pos == self.door_pos and not self.door_open:
            return False
        return True

    def neighbor(self, pos: Tuple[int, int], direction: str) -> Tuple[int, int]:
        dr, dc = DIR_DELTAS[direction]
        return (pos[0] + dr, pos[1] + dc)

    def describe_cell(self, pos: Tuple[int, int]) -> str:
        """Return a human-readable description of what's at pos (from agent's perspective)."""
        if not self.in_bounds(pos):
            return "wall"
        if pos in self.walls:
            return "wall"
        if pos == self.door_pos:
            return f"door ({'open' if self.door_open else 'closed'})"
        obj = self.cells.get(pos)
        if obj:
            return str(obj)
        return "empty"

    def get_adjacent_info(self) -> Dict[str, str]:
        """Return {direction: description} for the four neighbors of agent_pos."""
        return {
            d: self.describe_cell(self.neighbor(self.agent_pos, d))
            for d in ("NORTH", "SOUTH", "EAST", "WEST")
        }

    def object_at_direction(self, direction: str) -> Optional[GridObject]:
        pos = self.neighbor(self.agent_pos, direction)
        return self.cells.get(pos)

    def find_object(self, obj_id: str) -> Tuple[Optional[Tuple[int, int]], Optional[GridObject]]:
        for pos, obj in self.cells.items():
            if obj and obj.obj_id == obj_id:
                return pos, obj
        return None, None

    def all_objects(self) -> List[GridObject]:
        return [o for o in self.cells.values() if o is not None]

    def nearby_objects(self) -> List[GridObject]:
        """Objects in the four cardinal neighbors."""
        result = []
        for d in DIR_DELTAS:
            pos = self.neighbor(self.agent_pos, d)
            obj = self.cells.get(pos)
            if obj:
                result.append(obj)
        return result

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def try_move(self, direction: str) -> Tuple[bool, str]:
        target = self.neighbor(self.agent_pos, direction)
        if not self.in_bounds(target):
            return False, "wall"
        if target in self.walls:
            return False, "wall"
        if target == self.door_pos and not self.door_open:
            return False, "door_closed"
        if self.cells.get(target):
            return False, "blocked_by_object"
        self.agent_pos = target
        return True, "moved"

    def remove_object(self, obj_id: str) -> Optional[GridObject]:
        for pos, obj in list(self.cells.items()):
            if obj and obj.obj_id == obj_id:
                del self.cells[pos]
                return obj
        return None

    def spawn_bonus(
        self,
        color: str = "yellow",
        shape: str = "circle",
        size: str = "large",
    ) -> Optional[GridObject]:
        """Spawn a bonus object near the agent if one hasn't been spawned this episode.
        Color/shape are configurable so the simulator can wire it into rule chains."""
        if self.bonus_spawned:
            return None
        candidates = [self.neighbor(self.agent_pos, d) for d in DIR_DELTAS]
        for pos in candidates:
            if self.in_bounds(pos) and pos not in self.walls and pos != self.door_pos and pos not in self.cells:
                bonus = GridObject("bonus1", color, shape, size, 5)
                self.cells[pos] = bonus
                self.bonus_spawned = True
                return bonus
        return None

    def open_door(self):
        self.door_open = True

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    SHAPE_GLYPH = {"circle": "●", "square": "■", "triangle": "▲"}
    COLOR_CODE  = {"red": "R", "blue": "B", "green": "G", "yellow": "Y"}

    ANSI_COLOR = {"red": "\033[31m", "blue": "\033[34m", "green": "\033[32m", "yellow": "\033[33m"}
    ANSI_RESET = "\033[0m"
    ANSI_BOLD  = "\033[1m"
    ANSI_DIM   = "\033[2m"
    ANSI_AGENT = "\033[1;96m"   # bright cyan
    ANSI_DOOR_CLOSED = "\033[31m"
    ANSI_DOOR_OPEN   = "\033[32m"
    ANSI_WALL  = "\033[90m"     # dim grey

    def render_ascii(self, use_color: bool = True, show_legend: bool = True) -> str:
        c_color = self.ANSI_COLOR if use_color else {k: "" for k in self.ANSI_COLOR}
        c_reset = self.ANSI_RESET if use_color else ""
        c_bold  = self.ANSI_BOLD  if use_color else ""
        c_dim   = self.ANSI_DIM   if use_color else ""
        c_agent = self.ANSI_AGENT if use_color else ""
        c_dc    = self.ANSI_DOOR_CLOSED if use_color else ""
        c_do    = self.ANSI_DOOR_OPEN   if use_color else ""
        c_wall  = self.ANSI_WALL  if use_color else ""

        col_header = "       " + "   ".join(str(c) for c in range(self.SIZE))
        top    = "     ┌" + "┬".join(["───"] * self.SIZE) + "┐"
        sep    = "     ├" + "┼".join(["───"] * self.SIZE) + "┤"
        bottom = "     └" + "┴".join(["───"] * self.SIZE) + "┘"

        lines = [col_header, top]
        for r in range(self.SIZE):
            row_cells = []
            for c in range(self.SIZE):
                pos = (r, c)
                if pos == self.agent_pos:
                    cell = f"{c_agent} @ {c_reset}"
                elif pos in self.walls:
                    cell = f"{c_wall}▓▓▓{c_reset}"
                elif pos == self.door_pos:
                    if self.door_open:
                        cell = f"{c_do} d {c_reset}"
                    else:
                        cell = f"{c_dc} D {c_reset}"
                elif pos in self.cells and self.cells[pos]:
                    obj = self.cells[pos]
                    glyph = f"{self.COLOR_CODE[obj.color]}{self.SHAPE_GLYPH[obj.shape]}"
                    cell = f" {c_color[obj.color]}{c_bold}{glyph}{c_reset}"
                else:
                    cell = f"{c_dim} · {c_reset}"
                row_cells.append(cell)
            lines.append(f"   {r} │" + "│".join(row_cells) + "│")
            if r < self.SIZE - 1:
                lines.append(sep)
        lines.append(bottom)

        if not show_legend:
            return "\n".join(lines)

        lines.append("")
        lines.append("   Legend:  @ agent   D closed door   d open door   ▓ wall   · empty")
        lines.append(
            "           Colors: "
            f"{c_color['red']}R red{c_reset}  "
            f"{c_color['blue']}B blue{c_reset}  "
            f"{c_color['green']}G green{c_reset}  "
            f"{c_color['yellow']}Y yellow{c_reset}"
        )
        lines.append("           Shapes: ● circle  ■ square  ▲ triangle")

        objects = sorted(
            ((pos, obj) for pos, obj in self.cells.items() if obj),
            key=lambda x: (x[0][0], x[0][1]),
        )
        if objects:
            lines.append("   Objects on grid:")
            for (r, c), obj in objects:
                lines.append(
                    f"           ({r},{c}) {c_color[obj.color]}{obj.obj_id}{c_reset}: "
                    f"{obj.size} {obj.color} {obj.shape}"
                )
        return "\n".join(lines)