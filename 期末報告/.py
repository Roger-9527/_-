"""
最短路徑挑戰：你能追平 Dijkstra 嗎？

在有不同地形的地圖上，用最低的體力從起點走到終點，
再和 BFS、Dijkstra、A* 三種演算法比較成績。

執行：python algorithm_maze.py
只使用 Python 標準函式庫（Python 3.8 以上）。
"""

import heapq
import random
from collections import deque

# ============================================================
# 一、地圖與關卡設定
# ============================================================

WALL = 0  # 牆壁，不能走

# 地形：進入該格要花的體力 -> (名稱, 顏色)
TERRAIN = {
    1: ("平地", "#f3ecd8"),
    3: ("草叢", "#a9cf8a"),
    5: ("泥沼", "#c39a6b"),
    8: ("深水", "#7fb2dd"),
}
WALL_COLOR = "#3b4252"

# 每一關的 (欄數, 列數)
LEVELS = [(9, 7), (11, 8), (13, 9), (15, 11), (18, 13)]

DIRECTIONS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # 上、右、下、左


def neighbors(grid, cell):
    """列出 cell 上下左右可以走的格子。"""
    x, y = cell
    for dx, dy in DIRECTIONS:
        nx, ny = x + dx, y + dy
        if 0 <= ny < len(grid) and 0 <= nx < len(grid[0]) and grid[ny][nx] != WALL:
            yield nx, ny


def path_cost(grid, path):
    """路徑總體力。起點不計，之後每進入一格就加上該格的體力。"""
    return sum(grid[y][x] for x, y in path[1:])


# ============================================================
# 二、演算法
# 每個函式都回傳 (路徑, 探索順序)；走不到終點時路徑為 None
# ============================================================

def rebuild_path(came_from, goal):
    """從終點沿著「前一格」往回走，還原整條路徑。"""
    path = []
    cell = goal
    while cell is not None:
        path.append(cell)
        cell = came_from[cell]
    return path[::-1]


def bfs(grid, start, goal):
    """廣度優先搜尋：保證步數最少，但不管地形要花多少體力。"""
    queue = deque([start])
    came_from = {start: None}
    explored = []
    while queue:
        cell = queue.popleft()
        explored.append(cell)
        if cell == goal:
            return rebuild_path(came_from, goal), explored
        for nxt in neighbors(grid, cell):
            if nxt not in came_from:
                came_from[nxt] = cell
                queue.append(nxt)
    return None, explored


def cheapest_path(grid, start, goal, heuristic):
    """
    Dijkstra 與 A* 的共同骨架，差別只在優先順序：
        Dijkstra：g（已花的體力）
        A*      ：g + h（再加上到終點的預估體力）
    """
    best = {start: 0}  # 目前已知從起點到各格的最低體力，也就是 g
    came_from = {start: None}
    heap = [(heuristic(start), start)]
    done = set()
    explored = []
    while heap:
        _, cell = heapq.heappop(heap)
        if cell in done:
            continue  # 這是舊的紀錄，之前已用更低的體力處理過
        done.add(cell)
        explored.append(cell)
        if cell == goal:
            return rebuild_path(came_from, goal), explored
        for nxt in neighbors(grid, cell):
            new_cost = best[cell] + grid[nxt[1]][nxt[0]]
            if new_cost < best.get(nxt, float("inf")):
                best[nxt] = new_cost
                came_from[nxt] = cell
                heapq.heappush(heap, (new_cost + heuristic(nxt), nxt))
    return None, explored


def dijkstra(grid, start, goal):
    """保證總體力最低。"""
    return cheapest_path(grid, start, goal, lambda cell: 0)


def a_star(grid, start, goal):
    """
    同樣保證總體力最低，但會優先往終點的方向找。
    h 用曼哈頓距離：每格至少花 1 體力，所以 h 不會高估。
    """
    def manhattan(cell):
        return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])
    return cheapest_path(grid, start, goal, manhattan)


ALGORITHMS = {
    "BFS": (bfs, "#d1495b"),
    "Dijkstra": (dijkstra, "#2a6fbb"),
    "A*": (a_star, "#7b4bb3"),
}


# ============================================================
# 三、產生關卡與評分
# ============================================================

def make_level(cols, rows, rng=random):
    """隨機產生地圖，直到走得到終點，而且 BFS 找到的路比最佳解多花至少 15% 體力。"""
    start, goal = (0, rows - 1), (cols - 1, 0)
    while True:
        grid = [
            rng.choices([WALL, 1, 3, 5, 8], weights=[20, 34, 20, 15, 11], k=cols)
            for _ in range(rows)
        ]
        grid[start[1]][start[0]] = 1
        grid[goal[1]][goal[0]] = 1

        best_path, _ = dijkstra(grid, start, goal)
        if best_path is None:
            continue
        bfs_path, _ = bfs(grid, start, goal)
        if path_cost(grid, bfs_path) >= 1.15 * path_cost(grid, best_path):
            return grid, start, goal


def count_stars(cost, best, used_hint):
    """最佳解 3 星、多 15% 以內 2 星、多 40% 以內 1 星；用過提示最多 2 星。"""
    if cost <= best:
        stars = 3
    elif cost <= best * 1.15:
        stars = 2
    elif cost <= best * 1.40:
        stars = 1
    else:
        stars = 0
    return min(stars, 2) if used_hint else stars


# ============================================================
# 四、遊戲畫面
# ============================================================

BOARD_W, BOARD_H = 720, 520
PLAYER_COLOR = "#e8710a"
KEYS = {
    "Up": (0, -1), "Down": (0, 1), "Left": (-1, 0), "Right": (1, 0),
    "w": (0, -1), "s": (0, 1), "a": (-1, 0), "d": (1, 0),
}


def blend(color_a, color_b, ratio):
    """混合兩個顏色，ratio 是 color_b 的比例。"""
    a = [int(color_a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(color_b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(p + (q - p) * ratio):02x}" for p, q in zip(a, b))


class Game:
    def __init__(self, root):
        self.root = root
        root.title("最短路徑挑戰：你能追平 Dijkstra 嗎？")
        root.resizable(False, False)

        # 找一個系統有的中文字型
        installed = set(tkfont.families())
        candidates = ["Microsoft JhengHei", "PingFang TC", "Heiti TC",
                      "Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei"]
        self.font = next((f for f in candidates if f in installed), "TkDefaultFont")

        self.canvas = tk.Canvas(root, width=BOARD_W, height=BOARD_H,
                                bg="#e5e9f0", highlightthickness=0)
        self.canvas.grid(row=0, column=0, padx=12, pady=12)

        panel = ttk.Frame(root)
        panel.grid(row=0, column=1, sticky="ns", padx=(0, 12), pady=12)
        self.build_panel(panel)

        root.bind("<Key>", self.on_key)
        self.canvas.bind("<Button-1>", self.on_click)
        self.timer = None
        self.new_game()

    def build_panel(self, panel):
        self.title_label = ttk.Label(panel, font=(self.font, 18, "bold"))
        self.title_label.pack(anchor="w")
        self.cost_label = ttk.Label(panel, font=(self.font, 14))
        self.cost_label.pack(anchor="w", pady=(4, 8))

        legend = ttk.Frame(panel)
        legend.pack(anchor="w")
        for i, (cost, (name, color)) in enumerate(TERRAIN.items()):
            tk.Label(legend, text=str(cost), width=3, bg=color, fg="#222222",
                     font=(self.font, 11, "bold")).grid(row=i // 2, column=i % 2 * 2, pady=2)
            ttk.Label(legend, text=name, font=(self.font, 11)).grid(
                row=i // 2, column=i % 2 * 2 + 1, padx=(4, 14))

        self.message = ttk.Label(panel, font=(self.font, 11), wraplength=270,
                                 justify="left")
        self.message.pack(anchor="w", pady=10)

        tools = ttk.Frame(panel)
        tools.pack(anchor="w")
        self.undo_button = ttk.Button(tools, text="退一步", width=8, command=self.undo)
        self.reset_button = ttk.Button(tools, text="重走", width=8, command=self.reset)
        self.hint_button = ttk.Button(tools, text="提示", width=8, command=self.hint)
        for i, button in enumerate((self.undo_button, self.reset_button, self.hint_button)):
            button.grid(row=0, column=i, padx=(0, 4))

        # 過關後才會顯示的成績表
        self.table = ttk.Frame(panel)
        self.next_button = ttk.Button(panel, command=self.next_level)

    # ---------- 關卡流程 ----------

    def new_game(self):
        self.level = 0
        self.results = []
        self.load_level()

    def load_level(self):
        self.stop_animation()
        cols, rows = LEVELS[self.level]
        self.grid, self.start, self.goal = make_level(cols, rows)
        self.size = min(BOARD_W // cols, BOARD_H // rows)
        self.offset_x = (BOARD_W - self.size * cols) // 2
        self.offset_y = (BOARD_H - self.size * rows) // 2

        # 先讓三種演算法跑完，過關後再公布
        self.solutions = {
            name: func(self.grid, self.start, self.goal)
            for name, (func, _) in ALGORITHMS.items()
        }
        self.best = path_cost(self.grid, self.solutions["Dijkstra"][0])
        self.used_hint = False
        self.table.pack_forget()
        self.next_button.pack_forget()
        self.reset()

    def reset(self):
        self.path = [self.start]
        self.hint_cell = None
        self.state = "play"  # play：行走中、failed：體力花太多、done：過關
        self.message.config(
            text="用方向鍵或點相鄰的格子移動，從 S 走到 G。\n"
                 "格子上的數字是踏進去要花的體力，總和越低越好。")
        self.refresh()

    def next_level(self):
        if self.state != "done":
            return
        if self.level + 1 < len(LEVELS):
            self.level += 1
            self.load_level()
        else:
            self.new_game()

    # ---------- 玩家操作 ----------

    def on_key(self, event):
        key = event.keysym if len(event.keysym) > 1 else event.keysym.lower()
        if key in KEYS:
            dx, dy = KEYS[key]
            x, y = self.path[-1]
            self.move((x + dx, y + dy))
        elif key in ("z", "BackSpace"):
            self.undo()
        elif key == "r" and self.state != "done":
            self.reset()
        elif key == "h":
            self.hint()
        elif key == "Return":
            self.next_level()

    def on_click(self, event):
        self.move(((event.x - self.offset_x) // self.size,
                   (event.y - self.offset_y) // self.size))

    def move(self, cell):
        if self.state != "play" or cell not in neighbors(self.grid, self.path[-1]):
            return
        self.path.append(cell)
        self.hint_cell = None
        if cell == self.goal:
            self.finish()
        self.refresh()

    def undo(self):
        if self.state == "play" and len(self.path) > 1:
            self.path.pop()
            self.hint_cell = None
            self.refresh()

    def hint(self):
        """從目前位置跑一次 A*，標出最佳的下一格。"""
        if self.state != "play":
            return
        route, _ = a_star(self.grid, self.path[-1], self.goal)
        self.hint_cell = route[1]
        self.used_hint = True
        self.message.config(text="A* 建議走紫框的格子。\n這一關用過提示，最多拿 2 顆星。")
        self.refresh()

    def finish(self):
        cost = path_cost(self.grid, self.path)
        stars = count_stars(cost, self.best, self.used_hint)
        if stars == 0:
            self.state = "failed"
            self.message.config(
                text=f"到終點了，但花了 {cost} 體力，\n比最佳解多出 40% 以上。\n"
                     "按「重走」再試一次，試著繞開深水和泥沼。")
            return

        self.state = "done"
        self.results.append(stars)
        text = "★" * stars + "☆" * (3 - stars) + "\n"
        if cost == self.best:
            text += "追平 Dijkstra！\n沒有比這更省力的走法了。"
        else:
            text += f"最佳解是 {self.best}，你多花了 {cost - self.best} 體力。"
        if self.level + 1 == len(LEVELS):
            text += f"\n\n全部過關！總共 {sum(self.results)} / {3 * len(LEVELS)} 顆星。"
        self.message.config(text=text)
        self.show_table(cost)

    def show_table(self, cost):
        for widget in self.table.winfo_children():
            widget.destroy()
        rows = [("", "步數", "體力", "探索格數"),
                ("你", len(self.path) - 1, cost, "—")]
        for name, (path, explored) in self.solutions.items():
            rows.append((name, len(path) - 1, path_cost(self.grid, path), len(explored)))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                weight = "bold" if r == 0 or c == 0 else "normal"
                ttk.Label(self.table, text=str(value), font=(self.font, 11, weight)).grid(
                    row=r, column=c, padx=(0, 12), pady=2, sticky="w" if c == 0 else "e")
            if r >= 2:
                ttk.Button(self.table, text="播放", width=5,
                           command=lambda n=row[0]: self.play_animation(n)).grid(row=r, column=4)
        self.table.pack(anchor="w", pady=(14, 8))
        last = self.level + 1 == len(LEVELS)
        self.next_button.config(text="再玩一輪（Enter）" if last else "下一關（Enter）")
        self.next_button.pack(anchor="w", pady=6)

    # ---------- 搜尋過程動畫 ----------

    def stop_animation(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def play_animation(self, name):
        self.stop_animation()
        path, explored = self.solutions[name]
        color = ALGORITHMS[name][1]
        delay = max(15, 3000 // len(explored))  # 整段大約 3 秒

        def step(i):
            self.timer = None
            self.draw(explored[:i], color, path if i == len(explored) else None)
            if i < len(explored):
                self.timer = self.root.after(delay, step, i + 1)

        step(1)

    # ---------- 繪圖 ----------

    def refresh(self):
        self.title_label.config(text=f"第 {self.level + 1} / {len(LEVELS)} 關")
        self.cost_label.config(text=f"已花體力：{path_cost(self.grid, self.path)}")
        playing = "normal" if self.state == "play" else "disabled"
        self.undo_button.config(state=playing)
        self.hint_button.config(state=playing)
        self.reset_button.config(state="disabled" if self.state == "done" else "normal")
        self.draw()

    def center(self, cell):
        return (self.offset_x + (cell[0] + 0.5) * self.size,
                self.offset_y + (cell[1] + 0.5) * self.size)

    def draw_path(self, path, color, shift=0):
        if len(path) > 1:
            points = [v + shift for cell in path for v in self.center(cell)]
            self.canvas.create_line(*points, fill=color, width=max(4, self.size // 9),
                                    capstyle="round", joinstyle="round")

    def draw(self, explored=(), algo_color=None, algo_path=None):
        self.canvas.delete("all")
        explored = set(explored)
        s = self.size
        for y, row in enumerate(self.grid):
            for x, cost in enumerate(row):
                color = WALL_COLOR if cost == WALL else TERRAIN[cost][1]
                if (x, y) in explored:
                    color = blend(color, algo_color, 0.45)
                left, top = self.offset_x + x * s, self.offset_y + y * s
                self.canvas.create_rectangle(left, top, left + s, top + s,
                                             fill=color, outline="#ffffff")
                if cost != WALL and (x, y) not in (self.start, self.goal):
                    self.canvas.create_text(left + s * 0.2, top + s * 0.22, text=str(cost),
                                            fill="#222222",
                                            font=(self.font, max(9, s // 5)))

        self.draw_path(self.path, PLAYER_COLOR)
        if algo_path:
            self.draw_path(algo_path, algo_color, shift=s // 7)  # 錯開，避免蓋住玩家的路

        for cell, letter, color in ((self.start, "S", "#2e7d32"), (self.goal, "G", "#b71c1c")):
            cx, cy = self.center(cell)
            r = s * 0.32
            self.canvas.create_rectangle(cx - r, cy - r, cx + r, cy + r, fill=color, outline="")
            self.canvas.create_text(cx, cy, text=letter, fill="white",
                                    font=(self.font, max(11, s // 3), "bold"))

        if self.hint_cell:
            cx, cy = self.center(self.hint_cell)
            r = s * 0.42
            self.canvas.create_rectangle(cx - r, cy - r, cx + r, cy + r,
                                         outline="#7b4bb3", width=4)

        cx, cy = self.center(self.path[-1])
        r = s * 0.2
        self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r,
                                fill=PLAYER_COLOR, outline="white", width=2)


if __name__ == "__main__":
    try:
        import tkinter as tk
        from tkinter import font as tkfont, ttk
    except ImportError:
        raise SystemExit(
            "找不到 tkinter。\n"
            "macOS（Homebrew）：brew install python-tk\n"
            "Ubuntu / Debian：sudo apt install python3-tk")
    window = tk.Tk()
    Game(window)
    window.mainloop()
