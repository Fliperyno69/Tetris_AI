import time
import pygame
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv

# Import našeho vlastního prostředí
from custom_tetris import CustomTetrisEnv

# KONFIGURACE
MODEL_PATH = "models/tetris_champ_ckpt_55042048_steps.zip"  # Cesta k modelu
SCALE = 30  # Velikost jedné kostičky v pixelech
FPS = 15  # Rychlost hry (počet snímků za sekundu) - pro sledování ideální 5-10

# Barvy
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (50, 50, 50)
CYAN = (0, 255, 255)  # Barva padající kostky
BLUE = (0, 0, 255)  # Barva usazených kostek


def draw_grid(screen, grid):
    """Vykreslí herní mřížku."""
    rows, cols = grid.shape
    for r in range(rows):
        for c in range(cols):
            rect = pygame.Rect(c * SCALE, r * SCALE, SCALE, SCALE)
            pygame.draw.rect(screen, GRAY, rect, 1)  # Mřížka

            if grid[r][c] == 1:
                # Vykreslení plné kostky
                pygame.draw.rect(screen, BLUE, rect)
                # Malý okraj pro hezčí vzhled
                pygame.draw.rect(screen, WHITE, rect, 1)


def main():
    # 1. Inicializace prostředí a modelu
    # Musíme použít DummyVecEnv, protože model byl tak trénován
    env = DummyVecEnv([lambda: CustomTetrisEnv()])

    print(f"Loading model from {MODEL_PATH}...")
    try:
        model = DQN.load(MODEL_PATH, env=env)
    except FileNotFoundError:
        print("Model file not found! Train the model first.")
        return

    # 2. Inicializace Pygame
    pygame.init()
    # Získání rozměrů z vnitřního prostředí
    width = env.envs[0].width * SCALE
    height = env.envs[0].height * SCALE
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Filip's Tetris AI Viewer") # Trochu jsem ti upravil titulek okna ;)
    clock = pygame.time.Clock()

    obs = env.reset()

    running = True
    while running:
        # Obsluha zavření okna křížkem
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # 3. AI provede tah
        # deterministic=True je klíčové - AI hraje na plný výkon bez náhody
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, info = env.step(action)

        # 4. Vykreslování
        screen.fill(BLACK)

        # OPRAVA ZDE:
        # Získáme 2D mřížku přímo z vnitřní logiky hry, nikoliv z 'obs' (které je 1D).
        # Pokud se tvoje pole jmenuje v custom_tetris.py jinak (např. self.board), přepiš 'grid' na 'board'.
        current_grid = env.envs[0].grid

        draw_grid(screen, current_grid)

        pygame.display.flip()

        # Zpomalení hry, abychom stíhali sledovat myšlenky AI
        clock.tick(FPS)

        if dones[0]:
            print("Game Over! Restarting...")
            # Krátká pauza po prohře
            time.sleep(1)
            obs = env.reset()

    pygame.quit()


if __name__ == "__main__":
    main()