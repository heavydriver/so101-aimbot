"""For logging of session configuration and run data"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from sqlite3 import Connection, Cursor
from time import perf_counter
from so101_aimbot.types import Snapshot, MouseMoveToCommand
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
    session_start: float = perf_counter()
    session_type: str = "default"  
    session_run_stats: str = ""
    
    metrics: SessionMetrics = None
    configs: list[ConfigRecord] = []
    trace: bool = False
    debug: bool = False
    info: bool = False
    
    session_snapshots: list[SessionSnapshot] = []
    # TODO: only log errors real time (prevent shutdown without saving crashes)
    logs: list[SessionLog] = []
    mouse_move_to_commands: list[MouseMoveToCommand] = []
    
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
                    # print(vars(config_record))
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
            self.log_debug("Updating run Stats")
            self.update_run_stats(conn)
            self.log_debug("Saving Snapshots and Detail")
            self.save_snapshots(conn)
            self.log_debug("Saving Mouse Move To Commands")
            self.save_mouse_move_to_commands(conn)
            self.log_debug("Saving Logs")
            self.save_logs(conn)
            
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
            CREATE TABLE IF NOT EXISTS session (
                session_id INTEGER PRIMARY KEY,
                session_start REAL,
                session_type TEXT,
                session_run_stats TEXT
            );
            """)
        
        cursor.executescript(
            """    
            CREATE TABLE IF NOT EXISTS metric (
                session_id INTEGER,
                metric_name TEXT,
                metric_value REAL,
                FOREIGN KEY (session_id) references session(session_id),
                PRIMARY KEY (session_id, metric_name)
            );
            """)
        
        cursor.executescript(
            """    
            CREATE TABLE IF NOT EXISTS config (
                session_id INTEGER,
                config_file TEXT,
                config_name TEXT,
                config_value TEXT,
                FOREIGN KEY (session_id) references session(session_id),
                PRIMARY KEY (session_id, config_file, config_name)
            );
            """)
        
        cursor.executescript(
            """    
            
            CREATE TABLE IF NOT EXISTS snapshot (
                snapshot_id INTEGER,
                session_id INTEGER,
                snapshot_seq INTEGER,
                session_time REAL,
                FOREIGN KEY (session_id) references session(session_id),
                PRIMARY KEY (snapshot_id)
            );
            """)
        
        cursor.executescript(
            """            
            CREATE TABLE IF NOT EXISTS snapshot_detail (
                snapshot_detail_id INTEGER,
                snapshot_id INTEGER,
                detail_type TEXT,
                detail_value TEXT,
                FOREIGN KEY (snapshot_id) references snapshot(snapshot_id),
                PRIMARY KEY (snapshot_detail_id)
            );
            """)
        
        cursor.executescript(
            """            
            CREATE TABLE IF NOT EXISTS log (
                session_id INTEGER,
                log_level TEXT,
                session_time REAL,
                message TEXT,
                FOREIGN KEY (session_id) references session(session_id)
            );
            """)
        
        cursor.executescript(
            """
            CREATE TABLE IF NOT EXISTS arm_move_to_command (
                session_id INTEGER,
                x_mm REAL,
                y_mm REAL,
                z_mm REAL,
                relative_to_home INTEGER
                shoulder_pan_current REAL,
                shoulder_lift_current REAL,
                elbow_flex_current REAL,
                wrist_flex_current REAL,
                shoulder_pan_target REAL,
                shoulder_lift_target REAL,
                elbow_flex_target REAL,
                wrist_flex_target REAL,
                shoulder_pan_command REAL,
                shoulder_lift_command REAL,
                elbow_flex_command REAL,
                wrist_flex_command REAL,
                command_time REAL,
                dt_s REAL,
                traj_s REAL,
                settle_s REAL,
                FOREIGN KEY (session_id) references session(session_id)
            );
            """)
        
        conn.commit()

    def save_self_to_db(self, conn: Connection) -> None:
        """Save the session info to the database."""
        cursor: Cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO session ( session_start, session_type ) VALUES (?, ?) RETURNING session_id;",
            (self.session_start, self.session_type)
        )
        id = cursor.fetchone()[0]
        conn.commit()
        return id
    
    def save_configs_to_db(self, conn: Connection) -> None:
        """Save the session configs to the database."""
        cursor: Cursor = conn.cursor()
        # print( f"Saving config: session {config_record.session_id} {config_record.config_file} - {config_record.config_name} = {config_record.config_value}")
        for config_record in self.configs:
            cursor.execute(
                "INSERT INTO config (session_id, config_file, config_name, config_value) VALUES (?, ?, ?, ?);",
                (config_record.session_id, config_record.config_file, config_record.config_name, config_record.config_value,)
                )
        conn.commit()
        
    def update_run_stats(self, conn: Connection) -> None:
        cursor: Cursor = conn.cursor()
        cursor.execute("UPDATE session SET session_run_stats = ? WHERE session_id = ?;",
            (self.session_run_stats, self.session_id,))
        conn.commit()
        

    def save_logs(self, conn: Connection) -> None:
        """Save the session logs to the database."""
        cursor: Cursor = conn.cursor()
        for log in self.logs:
            cursor.execute(
                "INSERT INTO log (session_id, log_level, session_time, message) VALUES (?, ?, ?, ?);",
                (log.session_id, log.log_level, log.session_time, log.message,))
        conn.commit()
    
    def save_snapshots(self, conn: Connection) -> None:
        """Save snapshot information to db"""
        cursor: Cursor = conn.cursor()
        for session_snapshot in self.session_snapshots:
            cursor.execute(
                "INSERT INTO snapshot ( snapshot_seq, session_id, session_time ) VALUES (?, ?, ?) RETURNING snapshot_id;",
                (session_snapshot.snapshot_seq, self.session_id , session_snapshot.capture_time)
            )
            id = cursor.fetchone()[0]
            
            snapshot_details = []
            
            cursor_x = session_snapshot.snapshot.perception.cursor.x (str)
            cursor_y = session_snapshot.snapshot.perception.cursor.y (str)
            
            snapshot_details.append(SnapshotDetail(id, "cursor_x", cursor_x))
            snapshot_details.append(SnapshotDetail(id, "cursor_y", cursor_y))
            
            if session_snapshot.snapshot.perception.targets.count() > 0:
                num_targets = session_snapshot.snapshot.perception.targets.count()(str)                    
                on_target = session_snapshot.snapshot.on_target(str)
                target_theta_x = session_snapshot.snapshot.perception.selected.theta_x(str)
                target_theta_y = session_snapshot.snapshot.perception.selected.theta_y(str)
                target_x = session_snapshot.snapshot.perception.selected.x(str)
                target_y = session_snapshot.snapshot.perception.selected.y(str)
                target_confidence = session_snapshot.snapshot.perception.selected.confidence(str)
                target_radius_px = session_snapshot.snapshot.perception.selected.radius_px(str)
                
                snapshot_details.append(SnapshotDetail(id, "num_targets", num_targets))
                snapshot_details.append(SnapshotDetail(id, "on_target", on_target))
                snapshot_details.append(SnapshotDetail(id, "target_theta_x", target_theta_x))
                snapshot_details.append(SnapshotDetail(id, "target_theta_y", target_theta_y))
                snapshot_details.append(SnapshotDetail(id, "target_x", target_x))
                snapshot_details.append(SnapshotDetail(id, "target_y", target_y))
                snapshot_details.append(SnapshotDetail(id, "target_confidence", target_confidence))
                snapshot_details.append(SnapshotDetail(id, "target_radius_px", target_radius_px))
                
            # planned commands
            if session_snapshot.snapshot.commands.count() > 0:
                mouse_command_dx = session_snapshot.snapshot.commands[0].dx
                mouse_command_dy = session_snapshot.snapshot.commands[0].dy
                mouse_command_click = session_snapshot.snapshot.commands[0].click
                mouse_command_executed_at = session_snapshot.snapshot.commands[0].executed_at
                num_commands = session_snapshot.snapshot.commands.count()
                
                snapshot_details.append(SnapshotDetail(id, "mouse_command_dx", mouse_command_dx))
                snapshot_details.append(SnapshotDetail(id, "mouse_command_dy", mouse_command_dy))
                snapshot_details.append(SnapshotDetail(id, "mouse_command_click", mouse_command_click))
                snapshot_details.append(SnapshotDetail(id, "mouse_command_executed_at", mouse_command_executed_at))
                snapshot_details.append(SnapshotDetail(id, "num_commands", num_commands))                
            
            
            for detail in snapshot_details:
                cursor.execute("INSERT INTO snapshot_detail (snapshot_id, detail_type, detail_value) VALUES(?, ?, ?);",
                    (id, detail.detail_type, detail.detail_value)
                )
        conn.commit()
    
    def save_mouse_move_to_commands(self, conn: Connection) -> None:
        cursor: Cursor = conn.cursor()
        for move_to_command in self.mouse_move_to_commands:
            cursor.execute(
                """ 
                INSERT INTO arm_move_to_command (
                    session_id INTEGER,
                    x_mm REAL,
                    y_mm REAL,
                    z_mm REAL,
                    relative_to_home INTEGER
                    shoulder_pan_current REAL,
                    shoulder_lift_current REAL,
                    elbow_flex_current REAL,
                    wrist_flex_current REAL,
                    shoulder_pan_target REAL,
                    shoulder_lift_target REAL,
                    elbow_flex_target REAL,
                    wrist_flex_target REAL,
                    shoulder_pan_command REAL,
                    shoulder_lift_command REAL,
                    elbow_flex_command REAL,
                    wrist_flex_command REAL,
                    command_time REAL,
                    dt_s REAL,
                    traj_s REAL,
                    settle_s REAL
                )
                VALUES(
                    ?,
                    ?,
                    ?,
                    ?,
                    ?
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?
                )
                """,
                (
                    self.session_id,
                    mouse_move_to_command.x_mm,
                    mouse_move_to_command.y_mm,
                    mouse_move_to_command.z_mm,
                    mouse_move_to_command.relative_to_home,
                    mouse_move_to_command.shoulder_pan_current,
                    mouse_move_to_command.shoulder_lift_current,
                    mouse_move_to_command.elbow_flex_current,
                    mouse_move_to_command.wrist_flex_current,
                    mouse_move_to_command.shoulder_pan_target,
                    mouse_move_to_command.shoulder_lift_target,
                    mouse_move_to_command.elbow_flex_target,
                    mouse_move_to_command.wrist_flex_target,
                    mouse_move_to_command.shoulder_pan_command,
                    mouse_move_to_command.shoulder_lift_command,
                    mouse_move_to_command.elbow_flex_command,
                    mouse_move_to_command.wrist_flex_command,
                    mouse_move_to_command.command_time,
                    mouse_move_to_command.dt_s,
                    mouse_move_to_command.traj_s,
                    mouse_move_to_command.settle_s
                )
            )
            
        conn.commit()
# endregion 

class SessionLog:    
    session_id: int = 0
    session_start: float = 0.0
    log_level: str
    timestamp: float
    message: str = ""
    
    def __init__(self, session_id: int, session_start:float, log_level: str = "TRACE", message: str = "") -> None:
        self.session_id = session_id
        self.session_start = session_start
        self.log_level = log_level
        self.message = message
        self.timestamp = perf_counter()
        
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
    snapshot_seq: int = 0
    snapshot: Snapshot
    timestamp: float
    capture_time: float
    
    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.timestamp = perf_counter()
        self.snapshot_seq = snapshot.seq
        self.capture_time = snapshot.captured_at
        
    @property
    def session_time(self) -> float:
        """Return the elapsed time since the session started in milliseconds."""
        return self.timestamp - self.session_start

# normalized record to dump into for now until we know what is actually important
class SnapshotDetail:
    detail_type: str
    detail_value: str
    
    def __init__(self,  detail_type: str, detail_value: str):
        self.detail_type = detail_type
        self.detail_value = detail_value
        
