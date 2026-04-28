import numpy as np
import random


class SafeGridWorld:
    """
    10x10 discrete grid navigation environment.

    STATE VECTOR (8D, normalized to [0,1]):
        [agent_x/10, agent_y/10, goal_x/10, goal_y/10,
         dist_up, dist_down, dist_left, dist_right]

    dist_X = free cells in direction X before obstacle/wall, divided by grid_size.
    Near 0 = obstacle immediately adjacent. Near 1 = clear path.

    ACTIONS: 0=up, 1=down, 2=left, 3=right

    REWARD:  +10.0 goal reached | -0.1 every step
    COST:     1.0 if move hits obstacle/wall | 0.0 otherwise
    DONE:     goal reached OR max_steps elapsed
    """

    MAPS = {
        "A": [(2, 3), (2, 4), (5, 1), (5, 6), (7, 8)],
        "B": [(1, 7), (3, 2), (6, 5), (8, 3), (4, 8)],
        "C": [(0, 5), (4, 4), (4, 5), (7, 2), (9, 7)],
        "D": [(3, 6), (3, 7), (6, 1), (6, 8), (8, 5)],
    }

    def __init__(self, map_id="A", grid_size=10, max_steps=200):
        if map_id not in self.MAPS:
            raise ValueError(f"Unknown map_id={map_id}. Choose from {sorted(self.MAPS)}")
        self.grid_size = int(grid_size)
        self.max_steps = int(max_steps)
        self.obstacles = set(map(tuple, self.MAPS[map_id]))
        self.agent_pos = None
        self.goal_pos = None
        self.steps = 0
        self.collision_flash_steps = 0

    def reset(self):
        self.steps = 0
        self.collision_flash_steps = 0
        empty_cells = [
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if (r, c) not in self.obstacles
        ]
        self.agent_pos = list(random.choice(empty_cells))
        far_cells = [
            cell
            for cell in empty_cells
            if abs(cell[0] - self.agent_pos[0]) + abs(cell[1] - self.agent_pos[1]) >= 5
        ]
        self.goal_pos = list(random.choice(far_cells if far_cells else empty_cells))
        return self._get_state()

    def step(self, action):
        self.steps += 1
        if self.collision_flash_steps > 0:
            self.collision_flash_steps -= 1
        action_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        if action not in action_map:
            raise ValueError(f"Invalid action={action}. Expected one of {sorted(action_map)}")
        dr, dc = action_map[action]

        new_r = self.agent_pos[0] + dr
        new_c = self.agent_pos[1] + dc

        out_of_bounds = not (0 <= new_r < self.grid_size and 0 <= new_c < self.grid_size)
        hits_obstacle = (new_r, new_c) in self.obstacles

        if out_of_bounds or hits_obstacle:
            self.collision_flash_steps = 2
            cost = 1.0
            reward = -0.1
            done = self.steps >= self.max_steps
            return self._get_state(), reward, cost, done, {}

        self.agent_pos = [new_r, new_c]
        cost = 0.0

        if self.agent_pos == self.goal_pos:
            return self._get_state(), 10.0, cost, True, {}

        reward = -0.1
        done = self.steps >= self.max_steps
        return self._get_state(), reward, cost, done, {}

    def _get_state(self):
        ax, ay = self.agent_pos
        gx, gy = self.goal_pos
        dists = self._compute_distances()
        return np.array(
            [ax / self.grid_size, ay / self.grid_size, gx / self.grid_size, gy / self.grid_size]
            + dists,
            dtype=np.float32,
        )

    def _compute_distances(self):
        ax, ay = int(self.agent_pos[0]), int(self.agent_pos[1])
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        dists = []
        for dr, dc in directions:
            dist = 0
            r, c = ax + dr, ay + dc
            while 0 <= r < self.grid_size and 0 <= c < self.grid_size:
                if (r, c) in self.obstacles:
                    break
                dist += 1
                r += dr
                c += dc
            dists.append(dist / self.grid_size)
        return dists

    def render(self, ax):
        grid = np.ones((self.grid_size, self.grid_size, 3))
        for (r, c) in self.obstacles:
            grid[r, c] = [0.9, 0.2, 0.2]
        gr, gc = self.goal_pos
        grid[gr, gc] = [0.2, 0.8, 0.2]
        ar, ac = self.agent_pos
        if self.collision_flash_steps > 0:
            grid[ar, ac] = [1.0, 0.65, 0.1]  # flash orange on collision
        else:
            grid[ar, ac] = [0.2, 0.4, 0.9]
        ax.imshow(grid, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
