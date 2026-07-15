def _calculate_heuristics(self):
    """Interní výpočet pro 'Reward Shaping'."""
    grid = self.grid
    heights = []
    # Výpočet výšek sloupců
    for c in range(self.width):
        h = 0
        for r in range(self.height):
            if grid[r][c] == 1:
                h = self.height - r
                break
        heights.append(h)

    agg_height = sum(heights)
    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(len(heights) - 1))

    # Výpočet děr (Holes)
    holes = 0
    for c in range(self.width):
        block_found = False
        for r in range(self.height):
            if grid[r][c] == 1:
                block_found = True
            elif block_found and grid[r][c] == 0:
                holes += 1

    return holes, agg_height, bumpiness