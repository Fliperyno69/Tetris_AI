import asyncio
import base64
import io
import json  # Nový import pro balení dat
import pygame
import numpy as np
import websockets
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv

# Import našeho prostředí
from custom_tetris import CustomTetrisEnv

# KONFIGURACE
MODEL_PATH = "models/tetris_champ_ckpt_55042048_steps.zip"
SERVER_URL = "ws://127.0.0.1:8000/ws/stream_input"
SCALE = 20
FPS = 15


def get_grid_image(grid):
    """Vykreslí mřížku do paměti a vrátí jako base64 string."""
    rows, cols = grid.shape
    width, height = cols * SCALE, rows * SCALE

    surface = pygame.Surface((width, height))
    surface.fill((15, 23, 42))  # Barva pozadí (Dark Slate)

    for r in range(rows):
        for c in range(cols):
            rect = pygame.Rect(c * SCALE, r * SCALE, SCALE, SCALE)
            pygame.draw.rect(surface, (51, 65, 85), rect, 1)  # Mřížka

            if grid[r][c] == 1:
                # Plná kostka (Cyan)
                pygame.draw.rect(surface, (34, 211, 238), rect)
                pygame.draw.rect(surface, (255, 255, 255), rect, 1)  # Bílý okraj

    image_data = io.BytesIO()
    pygame.image.save(surface, image_data, "JPEG")
    image_data.seek(0)
    return base64.b64encode(image_data.getvalue()).decode("utf-8")


async def run_broadcast():
    print(f"Loading model from: {MODEL_PATH}")
    env = DummyVecEnv([lambda: CustomTetrisEnv()])

    try:
        model = DQN.load(MODEL_PATH, env=env)
    except FileNotFoundError:
        print("ERROR: Model file not found! Train the model first.")
        return

    pygame.init()
    obs = env.reset()

    print(f"Connecting to Server: {SERVER_URL}")
    try:
        async with websockets.connect(SERVER_URL) as websocket:
            print("Connected! Streaming with NEXT PIECE data...")

            while True:
                # 1. AI Tah
                action, _ = model.predict(obs, deterministic=True)
                obs, rewards, dones, info = env.step(action)

                # 2. Získání dat pro vizualizaci
                # POZOR: Obs je nyní vektor (1, 207). Musíme vzít prvních 200 čísel a udělat z nich mřížku.
                # env.envs[0] je instance CustomTetrisEnv uvnitř DummyVecEnv

                flat_grid = obs[0][:200]  # Prvních 200 čísel je mřížka
                current_grid = flat_grid.reshape(20, 10)  # Přetvarování zpět na 2D

                # Získání ID příští kostky přímo z prostředí
                next_piece_id = env.envs[0].next_piece_idx

                # 3. Generování obrázku a JSONu
                b64_image = get_grid_image(current_grid)

                payload = {
                    "image": b64_image,
                    "next_piece": int(next_piece_id)  # Musíme převést na int pro JSON
                }

                # 4. Odeslání JSONu místo čistého textu
                await websocket.send(json.dumps(payload))

                # 5. Časování
                await asyncio.sleep(1 / FPS)

                if dones[0]:
                    obs = env.reset()

    except ConnectionRefusedError:
        print("ERROR: Cannot connect to server.")
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    try:
        asyncio.run(run_broadcast())
    except KeyboardInterrupt:
        print("Stream stopped.")