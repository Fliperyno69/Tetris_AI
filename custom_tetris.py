import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random

# Definice tvarů
SHAPES = [
    [[1, 1, 1, 1]],  # I
    [[1, 1], [1, 1]],  # O
    [[1, 0, 0], [1, 1, 1]],  # J
    [[0, 0, 1], [1, 1, 1]],  # L
    [[0, 1, 1], [1, 1, 0]],  # S
    [[0, 1, 0], [1, 1, 1]],  # T
    [[1, 1, 0], [0, 1, 1]]  # Z
]


class CustomTetrisEnv(gym.Env):
    """
    World Champion Edition.
    Vstup: Mřížka + Next Piece.
    Odměny upravené pro experiment (žádný survival bonus, mírnější tresty za stavění).
    """
    metadata = {'render.modes': ['human', 'rgb_array']}

    def __init__(self):
        super(CustomTetrisEnv, self).__init__()

        self.height = 20
        self.width = 10
        self.action_space = spaces.Discrete(5)

        # VSTUP: 200 (Grid) + 7 (Next Piece One-Hot) = 207
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(207,), dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.grid = np.zeros((self.height, self.width), dtype=int)

        # Generování kusů
        self.current_piece_idx = random.randint(0, len(SHAPES) - 1)
        self.current_piece = SHAPES[self.current_piece_idx]
        self.piece_pos = [0, self.width // 2 - len(self.current_piece[0]) // 2]

        self.next_piece_idx = random.randint(0, len(SHAPES) - 1)

        self.game_over = False
        self.score = 0
        self.steps = 0
        return self._get_observation(), {}

    def step(self, action):
        if self.game_over:
            return self._get_observation(), 0, True, False, {}

        self.steps += 1

        # 1. ZRUŠENA Odměna za přežití (Dříve 0.01, teď 0.0, aby nefarmila body pasivitou)
        reward = 0.0

        old_pos = self.piece_pos.copy()
        old_shape = [row[:] for row in self.current_piece]

        # Pohyb
        if action == 1:
            self.piece_pos[1] -= 1
        elif action == 2:
            self.piece_pos[1] += 1
        elif action == 3:
            self.current_piece = [list(row) for row in zip(*self.current_piece[::-1])]
        elif action == 4:
            self.piece_pos[0] += 1

        # Kolize po pohybu
        if self._check_collision(self.piece_pos, self.current_piece):
            self.piece_pos = old_pos
            self.current_piece = old_shape

        # Gravitace
        self.piece_pos[0] += 1

        # Dopad
        if self._check_collision(self.piece_pos, self.current_piece):
            self.piece_pos[0] -= 1
            self._lock_piece()

            # --- VÝPOČET INTERNÍCH STATISTIK (Pro odměny) ---
            holes, agg_height, bumpiness = self._calculate_heuristics()
            lines_cleared = self._clear_lines()

            # --- AGRESIVNÍ ODMĚNY (The Secret Sauce) ---
            if lines_cleared == 1:
                reward += 1000
            elif lines_cleared == 2:
                reward += 2500
            elif lines_cleared == 3:
                reward += 5000
            elif lines_cleared == 4:
                reward += 10000

            # --- VÝCHOVNÉ TRESTY (Vybalancováno) ---
            # Tresty jsou mírnější, aby se nebála stavět.
            reward -= holes * 0.5        # Dříve 4.0
            reward -= agg_height * 0.1   # Dříve 0.5
            reward -= bumpiness * 0.1    # Dříve 0.25

            # Posun na další kus
            self.current_piece_idx = self.next_piece_idx
            self.current_piece = SHAPES[self.current_piece_idx]
            self.piece_pos = [0, self.width // 2 - len(self.current_piece[0]) // 2]

            self.next_piece_idx = random.randint(0, len(SHAPES) - 1)

            # Prohra
            if self._check_collision(self.piece_pos, self.current_piece):
                self.game_over = True
                reward -= 100  # Střední trest za smrt

        return self._get_observation(), reward, self.game_over, False, {}

    def _get_observation(self):
        # Mřížka (200)
        temp_grid = self.grid.copy()
        for r, row in enumerate(self.current_piece):
            for c, val in enumerate(row):
                if val:
                    if 0 <= r + self.piece_pos[0] < self.height and \
                            0 <= c + self.piece_pos[1] < self.width:
                        temp_grid[r + self.piece_pos[0]][c + self.piece_pos[1]] = 1

        flat_grid = temp_grid.flatten()

        # Next Piece (7)
        next_piece_vec = np.zeros(7, dtype=np.float32)
        next_piece_vec[self.next_piece_idx] = 1.0

        return np.concatenate((flat_grid, next_piece_vec)).astype(np.float32)

    def _calculate_heuristics(self):
        """Interní výpočet pro 'Reward Shaping'."""
        grid = self.grid
        heights = []
        for c in range(self.width):
            h = 0
            for r in range(self.height):
                if grid[r][c] == 1:
                    h = self.height - r
                    break
            heights.append(h)

        agg_height = sum(heights)
        bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(len(heights) - 1))

        holes = 0
        for c in range(self.width):
            block_found = False
            for r in range(self.height):
                if grid[r][c] == 1:
                    block_found = True
                elif block_found and grid[r][c] == 0:
                    holes += 1

        return holes, agg_height, bumpiness

    def _check_collision(self, pos, shape):
        for r, row in enumerate(shape):
            for c, val in enumerate(row):
                if val:
                    gr = r + pos[0]
                    gc = c + pos[1]
                    if gr >= self.height or gc < 0 or gc >= self.width:
                        return True
                    if gr >= 0 and self.grid[gr][gc]:
                        return True
        return False

    def _lock_piece(self):
        for r, row in enumerate(self.current_piece):
            for c, val in enumerate(row):
                if val:
                    if 0 <= r + self.piece_pos[0] < self.height:
                        self.grid[r + self.piece_pos[0]][c + self.piece_pos[1]] = 1

    def _clear_lines(self):
        full_rows = [i for i, row in enumerate(self.grid) if all(row)]
        count = len(full_rows)
        if count > 0:
            self.grid = np.delete(self.grid, full_rows, axis=0)
            self.grid = np.vstack([np.zeros((count, self.width), dtype=int), self.grid])
        return count