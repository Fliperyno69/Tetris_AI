import sqlite3
import time
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class DashboardCallback(BaseCallback):
    """
    Callback pro logování tréninkových metrik do SQLite pro Web Dashboard.
    """

    def __init__(self, db_path='tetris_live.db', check_freq=1000, verbose=0):
        super(DashboardCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.db_path = db_path
        self._init_db()
        self.episode_rewards = []
        self.start_time = time.time()

    def _init_db(self):
        """Vytvoří databázi a tabulku, pokud neexistují."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Tabulka pro logování historie
            cursor.execute('''
                           CREATE TABLE IF NOT EXISTS metrics
                           (
                               id
                               INTEGER
                               PRIMARY
                               KEY
                               AUTOINCREMENT,
                               timestamp
                               REAL,
                               step
                               INTEGER,
                               reward
                               REAL,
                               epsilon
                               REAL,
                               fps
                               REAL
                           )
                           ''')
            # Tabulka pro "live" stav (vždy jen jeden řádek)
            cursor.execute('''
                           CREATE TABLE IF NOT EXISTS live_status
                           (
                               id
                               INTEGER
                               PRIMARY
                               KEY,
                               status
                               TEXT,
                               current_step
                               INTEGER,
                               last_update
                               REAL
                           )
                           ''')
            conn.commit()

    def _on_step(self) -> bool:
        # Získání odměny z aktuálního kroku
        if 'dones' in self.locals and self.locals['dones'][0]:
            # Pokud epizoda skončila, zapiš výsledek
            if 'infos' in self.locals:
                info = self.locals['infos'][0]
                # Gym-tetris vrací specifické info, musíme ošetřit různé formáty
                # Pro účely ukázky bereme raw reward z monitoru nebo prostředí
                ep_reward = info.get('episode', {}).get('r', 0)
                self.episode_rewards.append(ep_reward)

        # Logování do DB každých X kroků
        if self.n_calls % self.check_freq == 0:
            self._log_metrics()

        return True

    def _log_metrics(self):
        # Výpočet průměrné odměny za posledních X epizod
        if len(self.episode_rewards) > 0:
            mean_reward = np.mean(self.episode_rewards[-100:])
        else:
            mean_reward = 0.0

        # Získání exploration rate (epsilon)
        epsilon = 0.0
        if hasattr(self.model, 'exploration_rate'):
            epsilon = self.model.exploration_rate

        # Výpočet FPS
        fps = int(self.num_timesteps / (time.time() - self.start_time))

        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                # 1. Insert do historie
                cursor.execute('''
                               INSERT INTO metrics (timestamp, step, reward, epsilon, fps)
                               VALUES (?, ?, ?, ?, ?)
                               ''', (time.time(), self.num_timesteps, mean_reward, epsilon, fps))

                # 2. Update live statusu
                cursor.execute('DELETE FROM live_status')
                cursor.execute('''
                               INSERT INTO live_status (id, status, current_step, last_update)
                               VALUES (1, 'TRAINING', ?, ?)
                               ''', (self.num_timesteps, time.time()))
                conn.commit()

            if self.verbose > 0:
                print(f"Log: Step {self.num_timesteps}, Reward: {mean_reward:.2f}")

        except Exception as e:
            print(f"DB Error: {e}")