import sqlite3
import csv
import io
import time
import os
from typing import List

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# --- KONFIGURACE ---
DB_PATH = "tetris_live.db"

# Inicializace aplikace
app = FastAPI(title="Tetris AI Dashboard API")

# CORS Middleware (Povolení všeho pro vývoj)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- WebSocket Manager (Hub pro video stream) ---
class ConnectionManager:
    def __init__(self):
        # Seznam připojených prohlížečů (diváků)
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        """Odešle zprávu (obrázek) všem připojeným klientům."""
        # Iterujeme přes kopii seznamu, abychom mohli bezpečně odebírat odpojené
        for connection in self.active_connections[:]:
            try:
                await connection.send_text(message)
            except Exception:
                self.disconnect(connection)


manager = ConnectionManager()


# --- Pydantic Modely ---
class LiveStatus(BaseModel):
    status: str
    current_step: int
    last_update: float
    is_active: bool
    command: str


class MetricPoint(BaseModel):
    step: int
    reward: float
    epsilon: float
    timestamp: float


# --- Pomocné funkce ---
def get_db_connection():
    # Timeout 10s řeší "Database is locked" při souběžném zápisu
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_control_table():
    """Zajistí, že existuje sloupec pro příkazy."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Zkusíme přidat sloupec command, pokud neexistuje
        try:
            cursor.execute("ALTER TABLE live_status ADD COLUMN command TEXT DEFAULT 'RUN'")
        except sqlite3.OperationalError:
            pass  # Sloupec už existuje
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"DB Init Warning: {e}")


# Spustíme kontrolu DB při startu serveru
init_control_table()


# --- ENDPOINTS (REST API) ---

@app.get("/status", response_model=LiveStatus)
def get_live_status():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM live_status LIMIT 1")
        row = cursor.fetchone()
        conn.close()

        if row:
            # Kontrola aktivity (60s timeout)
            is_active = (time.time() - row['last_update']) < 60
            # Bezpečné načtení commandu (pro zpětnou kompatibilitu)
            keys = row.keys()
            command = row['command'] if 'command' in keys else "RUN"

            return {
                "status": row['status'],
                "current_step": row['current_step'],
                "last_update": row['last_update'],
                "is_active": is_active,
                "command": command
            }
        else:
            return {"status": "WAITING", "current_step": 0, "last_update": 0, "is_active": False, "command": "RUN"}
    except Exception as e:
        # Vracíme fallback data, aby frontend nespadl
        return {"status": "ERROR", "current_step": 0, "last_update": 0, "is_active": False, "command": "RUN"}


@app.get("/metrics/history", response_model=List[MetricPoint])
def get_metrics_history(limit: int = 1000):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT step, reward, epsilon, timestamp FROM metrics ORDER BY step ASC")
    rows = cursor.fetchall()
    conn.close()

    data = [{"step": r['step'], "reward": r['reward'], "epsilon": r['epsilon'], "timestamp": r['timestamp']} for r in
            rows]

    # Downsampling (aby se graf nesekal při milionu bodů)
    if len(data) > limit:
        step_size = len(data) // limit
        return data[::step_size]
    return data


@app.get("/metrics/latest")
def get_latest_metric():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM metrics ORDER BY step DESC LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else {}


@app.post("/control/{action}")
def control_training(action: str):
    """
    Odešle příkaz tréninkovému procesu.
    Action: 'pause' nebo 'resume'
    """
    action = action.upper()
    if action not in ['PAUSE', 'RESUME']:
        raise HTTPException(status_code=400, detail="Invalid action. Use 'pause' or 'resume'.")

    new_status = "PAUSED" if action == "PAUSE" else "TRAINING"

    conn = get_db_connection()
    cursor = conn.cursor()
    # Aktualizujeme status i command
    cursor.execute("UPDATE live_status SET command = ?, status = ?", (action, new_status))
    conn.commit()
    conn.close()
    return {"message": f"Command {action} sent."}


@app.get("/export/csv")
def export_csv():
    """Stáhne veškerá tréninková data jako CSV soubor."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM metrics ORDER BY step ASC")
    rows = cursor.fetchall()
    conn.close()

    if not rows:
        raise HTTPException(status_code=404, detail="No data found")

    # Vytvoření CSV v paměti
    output = io.StringIO()
    writer = csv.writer(output)

    # Hlavička
    headers = rows[0].keys()
    writer.writerow(headers)

    # Data
    for row in rows:
        writer.writerow(row)

    output.seek(0)

    return StreamingResponse(
        io.BytesIO(output.getvalue().encode()),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=tetris_training_data.csv"}
    )


# --- WEBSOCKETS ---

@app.websocket("/ws/stream_input")
async def websocket_input(websocket: WebSocket):
    """Sem posílá Python skript obrázky."""
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            await manager.broadcast(data)
    except WebSocketDisconnect:
        print("Stream source disconnected")


@app.websocket("/ws/view")
async def websocket_view(websocket: WebSocket):
    """Sem se připojuje Web (Index.html)."""
    await manager.connect(websocket)
    try:
        while True:
            # Udržujeme spojení, čekáme na zprávy od klienta (pokud nějaké budou)
            # nebo na uzavření spojení
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# --- STATIC FILES ---
# Musí být úplně na konci, aby "nepřepsaly" API endpointy
if os.path.exists("static"):
    app.mount("/", StaticFiles(directory="static", html=True), name="static")
else:
    print("VAROVÁNÍ: Složka 'static' nebyla nalezena. Vytvořte ji a vložte do ní index.html.")

import uvicorn

if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)