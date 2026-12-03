"""For logging of session configuration and run data"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from sqlite3 import Connection, Cursor
from time import time
from so101_aimbot.pipeline import Snapshot
from so101_aimbot.eval.metrics import SessionMetrics
from so101_aimbot.config import load_config
import traceback
import json

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUTS_DIR = REPO_ROOT / "outputs"

SESSIONS_DB = OUTPUTS_DIR / "sessions.db"

SAVING_CONFIGS = ["camera", "mouse","robot", "perception"]
class SessionInfo:

    session_id: int = 0
    session_start: float = round(time() * 1000)
    session_type: str = "default"  
    session_run_stats: str = ""
    
    metrics: SessionMetrics = None
    configs: list[ConfigRecord] = []
    trace: bool = False
    debug: bool = False
    info: bool = False
    
    snapshots: list
    # TODO: only log errors real time (prevent shutdown without saving crashes)
    logs: list[SessionLog] = []
        
    # TODO: get and save video file
    
    def __init__(self, session_type: str = "default") -> SessionInfo:
        session_config = load_config("session")
        self.trace = bool(session_config.get("trace", False))
        self.debug = bool(session_config.get("debug", False))
        self.info = bool(session_config.get("info", False))
        """Initialize a SQLite database connection and create the sessions table if needed."""
        self.log_info(f"Initializing session of type '{session_type}'...")
        conn = Connection(SESSIONS_DB)
        
        try:
            self.init_db(conn)
            self.log_debug(f"Session database initialized at {SESSIONS_DB}")
        except Exception as e:
            print(f"Error initializing database: {e} - {traceback.format_exc()}")
            
        finally:
            conn.close()
        
        try:
            
            conn = Connection(SESSIONS_DB)
            self.session_type = session_type
            self.session_id = self.save_self_to_db(conn)
            self.metrics = SessionMetrics(session_id=self.session_id)
            # Save current config values to the database for this session
            for config_file in SAVING_CONFIGS:
                config_data = load_config(config_file)               
                for config_name, config_value in config_data.items():
                    config_record = ConfigRecord(
                        session_id=self.session_id,
                        config_file=config_file,
                        config_name=config_name,
                        config_value=json.dumps(config_value)  # Store as JSON string
                    )
                    self.configs.append(config_record)
                    print(vars(config_record))
            self.save_configs_to_db(conn)
            self.log_info(f"Session {self.session_id} initialized with type '{self.session_type}'")
        except Exception as e:
            print(f"Error initializing Session: {e} - {traceback.format_exc()}")
        finally:
            conn.close()
            
    def log_trace(self, message: str) -> None:
        if(self.trace):
            log_entry = SessionLog(session_id=self.session_id, session_start=self.session_start, log_level="TRACE", message=message)
            print(f"[TRACE]:{log_entry.session_time} - {message}")
            self.logs.append(log_entry)
            
    def log_debug(self, message: str) -> None:
        if(self.debug):
            log_entry = SessionLog(session_id=self.session_id, session_start=self.session_start, log_level="DEBUG", message=message)
            print(f"[DEBUG]:{log_entry.session_time} - {message}")
            self.logs.append(log_entry)
        
    def log_info(self, message: str) -> None:
        if(self.info):
            log_entry = SessionLog(session_id=self.session_id, session_start=self.session_start, log_level="INFO", message=message)
            print(f"[INFO]:{log_entry.session_time} - {message}")
            self.logs.append(log_entry)
    
    def end_session(self) -> None:
        """Finalize the session and save to the database."""
        self.log_info(f"Ending session {self.session_id}...")
        conn = Connection(SESSIONS_DB)
        try:
            self.update_run_stats(conn)
            self.save_logs_to_db(conn)
            self.save_snapshots(conn)
            
        except Exception as e:
            print(f"Error saving session end: {e} - {traceback.format_exc()}")
        finally:
            conn.close()
        
        

    
# region sql
    def init_db(self, conn: Connection) -> None:
        """Create the db tables needed if new."""
        cursor: Cursor = conn.cursor()
        cursor.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id INTEGER PRIMARY KEY,
                session_start REAL,
                session_type TEXT,
                session_run_stats TEXT
            );
            
            CREATE TABLE IF NOT EXISTS metrics (
                session_id INTEGER,
                metric_name TEXT,
                metric_value REAL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id),
                PRIMARY KEY (session_id, metric_name)
            );
            
            CREATE TABLE IF NOT EXISTS configs (
                session_id INTEGER,
                config_file TEXT,
                config_name TEXT,
                config_value TEXT,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id),
                PRIMARY KEY (session_id, config_file, config_name)
            );
            
            CREATE TABLE IF NOT EXISTS logs (
                session_id INTEGER,
                log_level TEXT,
                session_time REAL,
                message TEXT,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            );
            """)
        
        conn.commit()

    def save_self_to_db(self, conn: Connection) -> None:
        """Save the session info to the database."""
        cursor: Cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO sessions ( session_start, session_type ) VALUES (?, ?) RETURNING session_id;",
            (self.session_start, self.session_type)
        )
        id = cursor.fetchone()[0]
        conn.commit()
        return id
    
    def save_configs_to_db(self, conn: Connection) -> None:
        """Save the session configs to the database."""
        cursor: Cursor = conn.cursor()
        for config_record in self.configs:
            print( f"Saving config: session {config_record.session_id} {config_record.config_file} - {config_record.config_name} = {config_record.config_value}")
            cursor.execute(
                "INSERT INTO configs (session_id, config_file, config_name, config_value) VALUES (?, ?, ?, ?);",
                (config_record.session_id, config_record.config_file, config_record.config_name, config_record.config_value,)
                )
        conn.commit()
        
    def update_run_stats(self, conn: Connection) -> None:
        cursor = Cursor.conn.cursor()
        cursor.execute("UPDATE sessions SET session_run_stats = ? WHERE session_id = ?;",
            (self.session_run_stats, self.session_id,))
        conn.commit()
        

    def save_logs_to_db(self, conn: Connection) -> None:
        """Save the session logs to the database."""
        cursor: Cursor = conn.cursor()
        for log in self.logs:
            cursor.execute(
                "INSERT INTO logs (session_id, log_level, session_time, message) VALUES (?, ?, ?, ?);",
                (log.session_id, log.log_level, log.session_time, log.message,))
        conn.commit()
# endregion 

class SessionLog:
    
    session_id: int = 0
    session_start: float = 0.0
    log_level: str = "INFO"
    timestamp: float
    message: str = ""
    
    def __init__(self, session_id: int, session_start:float, log_level: str = "INFO", message: str = "") -> None:
        self.session_id = session_id
        self.session_start = session_start
        self.log_level = log_level
        self.message = message
        self.timestamp = time() * 1000
        
    @property
    def session_time(self) -> float:
        """Return the elapsed time since the session started in milliseconds."""
        return self.timestamp - self.session_start


class ConfigRecord:
    session_id: int = 0
    config_file: str = ""
    config_name: str = ""
    config_value: str = ""
    
    def __init__(self, session_id: int, config_file: str, config_name: str, config_value: str) -> None:
        self.session_id = session_id
        self.config_file = config_file
        self.config_name = config_name
        self.config_value = config_value
        
class SessionSnapshot:
    session_id: int = 0
    snapshot_id: int = 0
    snapshot: Snapshot
    timestamp: float
    capture_time: float
    
    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.timestamp = time() * 1000
        self.snapshot_id = snapshot.seq
        self.capture_time = snapshot.captured_at
        
    @property
    def session_time(self) -> float:
        """Return the elapsed time since the session started in milliseconds."""
        return self.timestamp - self.session_start

# normalized record to dump into for now until we know what is actually important
class SnapshotDetail:
    snapshot_id: int
    detail_type: str
    detail_value: str
    
    def __init__(self, snapshot_id: int, detail_type: str, detail_value: str):
        self.snapshot_id = snapshot_id
        self.detail_type = detail_type
        self.detail_value = detail_value
        
