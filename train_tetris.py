import os
import shutil
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList

# Importy z projektu
from custom_tetris import CustomTetrisEnv
from dashboard_logger import DashboardCallback

# --- CONFIG PRO WORLD CHAMPION RUN (BOMBA UPDATE) ---
DB_PATH = "tetris_live.db"
TIMESTEPS = 5000000  # 50 Milionů (cca 6-8 hodin)
MODEL_DIR = "models/"
LOG_DIR = "logs/"
MODEL_NAME = "tetris_world_champ"
MODEL_PATH = f"{MODEL_DIR}/{MODEL_NAME}.zip"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def make_env():
    env = CustomTetrisEnv()
    env = Monitor(env, LOG_DIR)
    return env


if __name__ == "__main__":
    print("--- Damon's WORLD CHAMPION Trainer Starting (BOMBA UPDATE) ---")
    print(f"Cíl: {TIMESTEPS} kroků")

    # 1. Čistý start (Doporučeno pro novou architekturu odměn)
    if os.path.exists(DB_PATH):
        try:
            os.remove(DB_PATH)
            print("⚠️ Stará databáze smazána.")
        except:
            pass

    env = DummyVecEnv([make_env])

    # 2. Velký mozek pro velkou hru
    policy_kwargs = dict(net_arch=[256, 256])

    # 3. Načtení nebo Start
    if os.path.exists(MODEL_PATH):
        print(f"✅ Pokračuji v tréninku: {MODEL_NAME}")
        model = DQN.load(MODEL_PATH, env=env)
        reset_timesteps = False
    else:
        print("🚀 Startuji nový trénink od nuly...")
        model = DQN(
            "MlpPolicy",
            env,
            verbose=1,
            # HYPERPARAMETRY PRO MISTROVSTVÍ (UPRAVENO DLE UČITELE)
            buffer_size=200000,          # ZVĚTŠENO: Lepší paměť pro dlouhý trénink
            learning_starts=50000,       # ZVĚTŠENO: Necháme ho déle sbírat data, než se začne učit
            batch_size=128,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            learning_rate=1e-4,

            # --- KLÍČOVÁ ZMĚNA OD UČITELE: EXPLORACE ---
            # Dlouhá explorace pro perfektní strategii (aby neuvízl v lokálním optimu)
            # 40 % času (20 milionů kroků!) bude zkoumat a objevovat komba.
            exploration_fraction=0.4,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.1,  # ZVÝŠENO z 0.02 na 0.1: Stále bude riskovat i na konci tréninku

            target_update_interval=1000,
            policy_kwargs=policy_kwargs,
            tensorboard_log=LOG_DIR
        )
        reset_timesteps = True

    # 4. Callbacky (Dashboard + Checkpointy)
    dashboard_callback = DashboardCallback(db_path=DB_PATH, check_freq=1000, verbose=0)

    # Ukládáme každých 500k kroků (pojistka)
    checkpoint_callback = CheckpointCallback(
        save_freq=500000,
        save_path=MODEL_DIR,
        name_prefix="tetris_champ_ckpt"
    )

    callback = CallbackList([checkpoint_callback, dashboard_callback])

    try:
        print("💤 Dobrou noc.")
        model.learn(total_timesteps=TIMESTEPS, callback=callback, reset_num_timesteps=reset_timesteps)
        model.save(f"{MODEL_DIR}/{MODEL_NAME}")
        print("🎉 Trénink dokončen.")
    except KeyboardInterrupt:
        print("🛑 Ukládám progres...")
        model.save(f"{MODEL_DIR}/{MODEL_NAME}")
        print("💾 Uloženo.")