# 🧠 TETRIS.AI – Deep Q-Network Agent & Live Dashboard

Tento projekt vznikl jako praktická část maturitní práce. Zabývá se aplikací zpětnovazebního učení (Reinforcement Learning) na klasickou hru Tetris. Součástí projektu není pouze samotný trénink neuronové sítě, ale také pokročilý telemetrický webový dashboard pro sledování chování umělé inteligence v reálném čase.

---

## 🚀 Hlavní funkce

- **Deep Q-Network (DQN):** Umělá inteligence využívající knihovnu `Stable-Baselines3` s architekturou `MlpPolicy` (256×256).
- **Vlastní herní prostředí:** Plně customizované prostředí Tetrisu postavené na standardu `Gymnasium`.
- **Live Web Dashboard:** Moderní responsivní webové rozhraní (Tailwind CSS, Dark mode) pro sledování AI.
- **Real-time telemetrie:** Přenos dat a grafiky přes WebSockets (FastAPI). Hra se renderuje na serveru a do prohlížeče se streamuje obraz, což šetří výpočetní výkon pro samotný trénink.
- **Analytika:** Živé grafy průměrné odměny a explorace (Chart.js), logování do SQLite databáze.

---

## 🛠️ Použité technologie

| Kategorie | Technologie |
|-----------|-------------|
| Jazyk | Python 3.x |
| AI & ML | `stable-baselines3`, `gymnasium`, `torch` |
| Backend & Stream | `FastAPI`, `uvicorn`, `websockets` |
| Hra | `pygame`, `numpy` |
| Frontend | `HTML5`, `Tailwind CSS`, `Chart.js` |

---

## 📂 Struktura projektu

```
tetris-ai/
├── logs/                 # v projektu zde nahrany nejsou musíte si je vytvořit
├── models/               # v projektu zde nahrany nejsou musíte si je vytvořit
├── custom_tetris.py      # Logika hry Tetris a definice Gymnasium prostředí (odměny, penalizace)
├── train_tetris.py       # Hlavní skript pro trénování DQN modelu (hyperparametry, callbacky)
├── dashboard_logger.py   # Callback pro ukládání metrik z tréninku do SQLite databáze
├── server.py             # FastAPI server – webové rozhraní + WebSocket komunikace
├── broadcast_game.py     # Načte model, nechá ho hrát a streamuje obraz do dashboardu
└── static/
    └── index.html        # Frontendový kód pro live dashboard
```

---

## ⚙️ Instalace a spuštění

### 1. Příprava prostředí

Doporučuje se vytvořit virtuální prostředí:

```bash
python -m venv .venv
```

Aktivace:

```bash
# Windows:
.venv\Scripts\activate

# Linux / Mac:
source .venv/bin/activate
```

Instalace závislostí:

```bash
pip install stable-baselines3[extra] gymnasium pygame fastapi uvicorn websockets numpy tensorboard
```

---

### 2. Spuštění webového dashboardu

Spusť lokální webový server:

```bash
python -m uvicorn server:app --reload
```

Otevři v prohlížeči: **[http://localhost:8000](http://localhost:8000)**

---

### 3. Trénink nového modelu

Spusť v novém terminálu:

```bash
python train_tetris.py
```

Data se průběžně logují do dashboardu přes SQLite a WebSocket.

---

### 4. Vysílání hry (Live Stream)

Pro sledování natrénovaného modelu bez dalšího tréninku:

```bash
python broadcast_game.py
```

Obraz začne okamžitě proudit do spuštěného webového dashboardu.

---

## 📊 Výsledky a analýza (Sparse Reward)

Model byl úspěšně trénován přes **250 milionů kroků**. V průběhu vývoje byl analyzován fenomén tzv. **lokálního optima** a **Sparse Reward** (řídké odměny).

Zatímco agent se velmi rychle naučil defenzivní strategii (stavět nízko a minimalizovat okamžité tresty za nerovnosti a díry), k objevení komplexní strategie vedoucí k maximální odměně (vyčištění 4 řádků najednou – **Tetris**) potřeboval:

- specifickou úpravu **Reward Shaping**,
- výrazné prodloužení fáze explorace (**Epsilon zvednuto na 40 % času tréninku**).

> Detailní analýza tohoto jevu je součástí textu maturitní práce.

---

## 👨‍💻 Autor

**Filip** – Maturitní projekt (2025/2026)
