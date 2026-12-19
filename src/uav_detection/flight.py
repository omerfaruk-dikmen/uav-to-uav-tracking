"""Aşama 4: görev bilgisayarı ↔ uçuş kontrol kartı (ArduPlane SITL) MAVLink bağlantısı.

Kalkış (video başlamadan önce, `prepare`):
    PARAM_SET TKOFF_ALT → DO_SET_MODE TAKEOFF → COMPONENT_ARM_DISARM (hazır olana kadar tekrar)
    → güvenli irtifanın %95'i → DO_SET_MODE GUIDED → DO_REPOSITION (o anki konum, güvenli irtifa)
Uçuş (`start` sonrası arka plan iş parçacığı):
    telemetri okuma, 1 Hz HEARTBEAT, `komut_hz` ile AttitudeCommander kararı:
    Command → SET_ATTITUDE_TARGET (roll/pitch, gövde hızları ve gaz yok sayılır)
    Loiter  → DO_REPOSITION (o anki konumda nokta etrafında dönme)
Video döngüsü yalnız `set_guidance()` çağırır; MAVLink yüzünden hiç beklemez.
İniş (`land`, menüde Q): iş parçacığı durur → ev noktasına mini görev (2 yaklaşma noktası +
NAV_LAND) yüklenir → AUTO → disarm olana kadar beklenir.
"""

import csv
from dataclasses import dataclass
from datetime import datetime
import logging
import math
from pathlib import Path
import threading
import time

from pymavlink import mavutil

from .command import AttitudeCommander, Command, Loiter, Telemetry, euler_to_quaternion
from .guidance import STALE_MS


LOG = logging.getLogger("uav_detection.flight")
M = mavutil.mavlink
MODE_AUTO, MODE_TAKEOFF, MODE_GUIDED = 10, 13, 15
EARTH_M_PER_DEG = 111_320
MODE_NAMES = mavutil.mode_mapping_apm  # ArduPlane mod numarası → ad
# Gövde açısal hızları (bit 0–2) ve gaz (bit 6) yok sayılır: yalnız roll/pitch açısı. Gaz TECS'te.
ATTITUDE_TYPE_MASK = (M.ATTITUDE_TARGET_TYPEMASK_BODY_ROLL_RATE_IGNORE
                      | M.ATTITUDE_TARGET_TYPEMASK_BODY_PITCH_RATE_IGNORE
                      | M.ATTITUDE_TARGET_TYPEMASK_BODY_YAW_RATE_IGNORE
                      | M.ATTITUDE_TARGET_TYPEMASK_THROTTLE_IGNORE)
STREAMS_HZ = {M.MAVLINK_MSG_ID_GLOBAL_POSITION_INT: 10, M.MAVLINK_MSG_ID_ATTITUDE: 10,
              M.MAVLINK_MSG_ID_NAV_CONTROLLER_OUTPUT: 5, M.MAVLINK_MSG_ID_HEARTBEAT: 1}
LOG_HZ = 2
GUIDANCE_STALE_S = STALE_MS / 1000
CSV_FIELDS = ("zaman_s", "yatay", "dikey", "ex", "ey", "eylem", "koruma", "roll_cmd", "pitch_cmd",
              "roll", "pitch", "nav_roll", "nav_pitch", "irtifa_m", "mod")
DEFAULT_LOG_DIR = Path(__file__).resolve().parents[2] / "outputs" / "sitl-komutlar"


class FlightError(RuntimeError):
    pass


def offset(lat: float, lon: float, bearing_deg: float, distance_m: float) -> tuple[float, float]:
    """(lat, lon) noktasından `bearing_deg` yönünde `distance_m` (düz dünya; birkaç km için yeterli)."""
    bearing = math.radians(bearing_deg)
    dlat = distance_m * math.cos(bearing) / EARTH_M_PER_DEG
    dlon = distance_m * math.sin(bearing) / (EARTH_M_PER_DEG * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def landing_mission(home_lat: float, home_lon: float, runway_deg: float, cfg: dict):
    """Görev öğeleri: (komut, lat, lon, irtifa_m). Sıra 0 ev noktası (ArduPilot onu ev sayar).

    Yaklaşma noktaları pistin gerisinde (pist yönünün tersinde) dizilir; uçak ev noktasına
    pist yönünde süzülür.
    """
    back = (runway_deg + 180) % 360
    distance, altitude = cfg["inis_yaklasma_m"], cfg["inis_yaklasma_irtifa_m"]
    far = offset(home_lat, home_lon, back, 2 * distance)
    near = offset(home_lat, home_lon, back, distance)
    return [
        (M.MAV_CMD_NAV_WAYPOINT, home_lat, home_lon, 0.0),
        (M.MAV_CMD_NAV_WAYPOINT, *far, 2 * altitude),
        (M.MAV_CMD_NAV_WAYPOINT, *near, altitude),
        (M.MAV_CMD_NAV_LAND, home_lat, home_lon, 0.0),
    ]


def _reason(action) -> str:
    if isinstance(action, Command):
        return f"{action.reason} {action.guard}"
    return "LOITER" if isinstance(action, Loiter) else ""


@dataclass
class State:
    mode: int | None = None
    armed: bool = False
    alt_m: float | None = None
    lat: int = 0
    lon: int = 0
    position_time: float | None = None
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    nav_roll: float | None = None
    nav_pitch: float | None = None

    @property
    def mode_name(self) -> str:
        return MODE_NAMES.get(self.mode, str(self.mode))


class FlightLink:
    def __init__(self, flight: dict, log_dir: Path = DEFAULT_LOG_DIR, clock=time.monotonic):
        self.cfg = flight
        self.clock = clock
        self.state = State()
        self.lock = threading.Lock()
        self.guidance: dict | None = None
        self.guidance_time = float("-inf")
        self.commander = AttitudeCommander(flight)
        self.last_action: Command | Loiter | None = None
        self.min_alt: float | None = None  # GUIDED hazır olduktan sonraki en düşük irtifa
        self.log_dir = log_dir
        self.master = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.prearm: list[str] = []
        self.home: tuple[float, float] | None = None  # kalkıştan önceki yer konumu (derece)
        self.runway_deg: float | None = None          # kalkıştan önceki burun yönü

    # --- bağlantı ve telemetri -------------------------------------------------------------
    def connect(self, timeout: float = 30):
        address = self.cfg["baglanti"]
        LOG.info("Uçuş kontrol kartına bağlanılıyor: %s", address)
        try:
            self.master = mavutil.mavlink_connection(
                address, source_system=1, source_component=M.MAV_COMP_ID_ONBOARD_COMPUTER,
                autoreconnect=True)
        except OSError as exc:
            raise FlightError(f"{address} bağlantısı kurulamadı ({exc}). SITL çalışıyor mu? "
                              "(python scripts/start_sitl.py)") from exc
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            msg = self.master.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
            # Mission Planner'ın (GCS) yönlendirilen heartbeat'ini değil otopilotunkini bekle.
            if msg is not None and msg.autopilot != M.MAV_AUTOPILOT_INVALID and msg.type != M.MAV_TYPE_GCS:
                self.master.target_system = msg.get_srcSystem()
                self.master.target_component = msg.get_srcComponent()
                self._handle(msg)
                break
        else:
            raise FlightError(f"{address} adresinden {timeout:.0f} sn heartbeat gelmedi. SITL çalışıyor mu?")
        for message_id, hz in STREAMS_HZ.items():
            self.master.mav.command_long_send(self.master.target_system, self.master.target_component,
                                              M.MAV_CMD_SET_MESSAGE_INTERVAL, 0, message_id, 1e6 / hz,
                                              0, 0, 0, 0, 0)
        self._pump(1.0)
        LOG.info("Bağlandı: sistem %d | mod %s | %s | irtifa %s m", self.master.target_system,
                 self.state.mode_name, "ARMED" if self.state.armed else "DISARMED",
                 "?" if self.state.alt_m is None else f"{self.state.alt_m:.0f}")

    def _handle(self, msg):
        kind = msg.get_type()
        now = self.clock()
        with self.lock:
            state = self.state
            if kind == "HEARTBEAT":
                if (msg.get_srcSystem() == self.master.target_system
                        and msg.get_srcComponent() == self.master.target_component):
                    state.mode = msg.custom_mode
                    state.armed = bool(msg.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
            elif kind == "GLOBAL_POSITION_INT":
                state.alt_m, state.lat, state.lon = msg.relative_alt / 1000, msg.lat, msg.lon
                state.position_time = now
            elif kind == "ATTITUDE":
                state.roll_deg, state.pitch_deg = math.degrees(msg.roll), math.degrees(msg.pitch)
                state.yaw_deg = math.degrees(msg.yaw) % 360
            elif kind == "NAV_CONTROLLER_OUTPUT":
                state.nav_roll, state.nav_pitch = msg.nav_roll, msg.nav_pitch
        if kind == "STATUSTEXT":
            text = msg.text.rstrip("\x00")
            if text.startswith("PreArm") or text.startswith("Arm"):
                self.prearm.append(text)
            LOG.debug("FC: %s", text)
        return kind

    def _pump(self, seconds: float = 0.0, until=None):
        """Mesajları okur; `until(msg)` doğruysa o mesajı döndürür."""
        deadline = self.clock() + seconds
        while True:
            remaining = deadline - self.clock()
            msg = self.master.recv_match(blocking=remaining > 0, timeout=max(0.0, min(0.1, remaining)))
            if msg is not None:
                if msg.get_type() == "BAD_DATA":
                    continue
                self._handle(msg)
                if until is not None and until(msg):
                    return msg
            elif remaining <= 0:
                return None

    def snapshot(self) -> State:
        with self.lock:
            return State(**vars(self.state))

    def telemetry(self) -> Telemetry | None:
        state = self.snapshot()
        if state.alt_m is None or state.position_time is None:
            return None
        return Telemetry(state.position_time, state.alt_m, state.roll_deg, state.pitch_deg,
                         state.mode == MODE_GUIDED)

    # --- komut yardımcıları ----------------------------------------------------------------
    def _command(self, command: int, *params, timeout: float = 3.0) -> int | None:
        master = self.master
        master.mav.command_long_send(master.target_system, master.target_component, command, 0,
                                     *(list(params) + [0] * (7 - len(params))))
        ack = self._pump(timeout, lambda m: m.get_type() == "COMMAND_ACK" and m.command == command)
        return None if ack is None else ack.result

    def set_mode(self, mode: int, timeout: float = 5.0):
        result = self._command(M.MAV_CMD_DO_SET_MODE, M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mode)
        if result not in (None, M.MAV_RESULT_ACCEPTED):
            raise FlightError(f"{MODE_NAMES.get(mode, mode)} moduna geçilemedi (sonuç {result}).")
        confirmed = self._pump(timeout, lambda m: self.snapshot().mode == mode)
        if confirmed is None and self.snapshot().mode != mode:
            raise FlightError(f"{MODE_NAMES.get(mode, mode)} modu heartbeat ile doğrulanamadı.")
        LOG.info("Mod: %s", MODE_NAMES.get(mode, mode))

    def set_param(self, name: str, value: float):
        self.master.mav.param_set_send(self.master.target_system, self.master.target_component,
                                       name.encode(), value, M.MAV_PARAM_TYPE_REAL32)
        reply = self._pump(3, lambda m: m.get_type() == "PARAM_VALUE" and m.param_id == name)
        if reply is None or abs(reply.param_value - value) > 1e-3:
            raise FlightError(f"{name}={value} parametresi yazılamadı.")

    def send_reposition(self, lat: int, lon: int, alt_m: float):
        """GUIDED'da (lat, lon) etrafında `alt_m` (eve göre) irtifada dönme noktası."""
        self.master.mav.command_int_send(
            self.master.target_system, self.master.target_component,
            M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, M.MAV_CMD_DO_REPOSITION, 0, 0,
            -1, M.MAV_DO_REPOSITION_FLAGS_CHANGE_MODE, 0, 0, lat, lon, alt_m)

    def send_attitude(self, roll_deg: float, pitch_deg: float):
        self.master.mav.set_attitude_target_send(
            int(self.clock() * 1000) & 0xFFFFFFFF, self.master.target_system,
            self.master.target_component, ATTITUDE_TYPE_MASK,
            euler_to_quaternion(roll_deg, pitch_deg), 0, 0, 0, 0)

    def send_heartbeat(self):
        self.master.mav.heartbeat_send(M.MAV_TYPE_ONBOARD_CONTROLLER, M.MAV_AUTOPILOT_INVALID, 0, 0,
                                       M.MAV_STATE_ACTIVE)

    # --- kalkış ----------------------------------------------------------------------------
    def prepare(self, arm_timeout: float = 120, climb_timeout: float = 180):
        """Uçağı güvenli irtifada GUIDED moda getirir; zaten oradaysa kalkışı atlar."""
        safe = self.cfg["guvenli_irtifa_m"]
        state = self.snapshot()
        airborne = state.armed and state.alt_m is not None and state.alt_m > self.cfg["min_irtifa_m"]
        if airborne and state.mode == MODE_GUIDED:
            LOG.info("Uçak zaten havada ve GUIDED (%.0f m); kalkış atlandı.", state.alt_m)
            return
        if not airborne:
            self._takeoff(safe, arm_timeout, climb_timeout)
        self.set_mode(MODE_GUIDED)
        state = self.snapshot()
        self.send_reposition(state.lat, state.lon, safe)
        self._pump(1.0)
        state = self.snapshot()
        LOG.info("Uçak hazır: %s, %.0f m (dönme noktası %.0f m)", state.mode_name, state.alt_m, safe)

    def _takeoff(self, safe: float, arm_timeout: float, climb_timeout: float):
        state = self.snapshot()
        if state.position_time is not None:
            # Yerdeyken: iniş için pist yönü ve ev noktası yedeği.
            self.home = (state.lat / 1e7, state.lon / 1e7)
            self.runway_deg = state.yaw_deg
            LOG.info("Pist yönü %.0f° (iniş için kaydedildi).", self.runway_deg)
        self.set_param("TKOFF_ALT", safe)
        self.set_mode(MODE_TAKEOFF)
        LOG.info("Arm ediliyor (GPS/EKF hazır olana kadar denenecek)...")
        deadline = self.clock() + arm_timeout
        while not self.snapshot().armed:
            if self.clock() > deadline:
                reasons = "; ".join(dict.fromkeys(self.prearm[-5:])) or "neden bildirilmedi"
                raise FlightError(f"{arm_timeout:.0f} sn içinde arm edilemedi: {reasons}")
            self._command(M.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            self._pump(2.0, lambda m: self.snapshot().armed)
        LOG.info("Arm edildi; TAKEOFF ile %.0f m'ye tırmanılıyor.", safe)
        deadline = self.clock() + climb_timeout
        next_log = self.clock()
        while (self.snapshot().alt_m or 0) < 0.95 * safe:
            if self.clock() > deadline:
                raise FlightError(f"{climb_timeout:.0f} sn içinde {safe:.0f} m'ye çıkılamadı.")
            if self.snapshot().mode != MODE_TAKEOFF:
                raise FlightError(f"Kalkış sırasında mod değişti: {self.snapshot().mode_name}")
            if self.clock() >= next_log:
                LOG.info("Tırmanış: %.0f m", self.snapshot().alt_m or 0)
                next_log += 5
            self._pump(0.5)

    # --- uçuş iş parçacığı -----------------------------------------------------------------
    def set_guidance(self, guidance: dict | None):
        """Video döngüsü her karede çağırır. Döngü takılırsa (ör. yer bağlantısı koptu)
        son yönlendirme GUIDANCE_STALE_S sonra hedef yok sayılır; eski komut sürdürülmez."""
        with self.lock:
            self.guidance, self.guidance_time = guidance, self.clock()

    def start(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"{datetime.now():%Y%m%d-%H%M%S}.csv"
        self.thread = threading.Thread(target=self._run, name="mavlink", daemon=True)
        self.thread.start()
        LOG.info("MAVLink komut döngüsü %d Hz | kayıt: %s", self.cfg["komut_hz"], self.log_path)

    def _run(self):
        period = 1 / self.cfg["komut_hz"]
        next_command = next_heartbeat = next_log = self.clock()
        started = self.clock()
        # Satır tamponlu: süreç beklenmedik kapanırsa da kayıt kaybolmaz.
        with self.log_path.open("w", newline="", encoding="utf-8", buffering=1) as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_FIELDS)
            while not self.stop_event.is_set():
                self._pump(max(0.0, min(next_command, next_heartbeat) - self.clock()))
                now = self.clock()
                if now >= next_heartbeat:
                    self.send_heartbeat()
                    next_heartbeat += 1
                if now < next_command:
                    continue
                next_command = max(next_command + period, now - period)
                with self.lock:
                    guidance = self.guidance
                    if now - self.guidance_time > GUIDANCE_STALE_S:
                        guidance = None
                action = self.commander.update(guidance, self.telemetry(), now)
                state = self.snapshot()
                if isinstance(action, Command):
                    self.send_attitude(action.roll_deg, action.pitch_deg)
                elif isinstance(action, Loiter):
                    self.send_reposition(state.lat, state.lon, self.cfg["guvenli_irtifa_m"])
                    LOG.info("MAVLink: %s → DO_REPOSITION, %.0f m'de nokta etrafında dönme",
                             action.reason, self.cfg["guvenli_irtifa_m"])
                if state.alt_m is not None and state.mode == MODE_GUIDED:
                    self.min_alt = state.alt_m if self.min_alt is None else min(self.min_alt, state.alt_m)
                changed = _reason(action) != _reason(self.last_action)
                self.last_action = action
                self._write(writer, now - started, guidance, action, state)
                # Terminal: eylem değişince hemen, sonra en fazla LOG_HZ.
                if changed or (action is not None and now >= next_log):
                    next_log = now + 1 / LOG_HZ
                    LOG.info("MAVLink: %s", self.status_text(state, action, long=True))

    @staticmethod
    def _write(writer, elapsed, guidance, action, state):
        guidance = guidance or {}
        if isinstance(action, Command):
            name, guard, roll, pitch = action.reason, action.guard, action.roll_deg, action.pitch_deg
        else:
            name, guard, roll, pitch = ("LOITER" if isinstance(action, Loiter) else "BEKLE"), "", "", ""
        writer.writerow([f"{elapsed:.2f}", guidance.get("yatay", guidance.get("hedef", "")),
                         guidance.get("dikey", ""), guidance.get("ex", ""), guidance.get("ey", ""),
                         name, guard, roll, pitch, f"{state.roll_deg:.1f}", f"{state.pitch_deg:.1f}",
                         state.nav_roll, state.nav_pitch,
                         "" if state.alt_m is None else f"{state.alt_m:.1f}", state.mode_name])

    def status_text(self, state: State | None = None, action=None, long: bool = False) -> str:
        """Alt bant / terminal özeti; komut ile gerçekleşen açıyı yan yana verir."""
        state = state or self.snapshot()
        action = self.last_action if action is None else action
        alt = "?" if state.alt_m is None else f"{state.alt_m:.0f}m"
        if isinstance(action, Command):
            guard = f" {action.guard}" if action.guard else ""
            text = (f"{action.reason}{guard} yatis {state.roll_deg:.0f}/{action.roll_deg:.0f} "
                    f"yunuslama {state.pitch_deg:.0f}/{action.pitch_deg:.0f}")
        else:
            text = f"DONME yatis {state.roll_deg:.0f}"
        if long:
            return f"{state.mode_name} {alt} | {text} (gerçek/komut, derece)"
        return f"SITL {state.mode_name} {alt} {text}"

    # --- iniş ------------------------------------------------------------------------------
    def _stop_thread(self) -> bool:
        if self.thread is None:
            return False
        self.stop_event.set()
        self.thread.join(2)
        self.thread = None
        return True

    def _home_position(self) -> tuple[float, float]:
        self.master.mav.command_long_send(self.master.target_system, self.master.target_component,
                                          M.MAV_CMD_REQUEST_MESSAGE, 0,
                                          M.MAVLINK_MSG_ID_HOME_POSITION, 0, 0, 0, 0, 0, 0)
        msg = self._pump(3, lambda m: m.get_type() == "HOME_POSITION")
        if msg is not None:
            return msg.latitude / 1e7, msg.longitude / 1e7
        if self.home is not None:
            LOG.warning("HOME_POSITION gelmedi; kalkış konumu ev sayıldı.")
            return self.home
        raise FlightError("Ev konumu alınamadı; iniş görevi kurulamadı.")

    def upload_mission(self, items, timeout: float = 10):
        """MISSION_COUNT → (MISSION_REQUEST[_INT] → MISSION_ITEM_INT)* → MISSION_ACK."""
        master = self.master
        master.mav.mission_count_send(master.target_system, master.target_component, len(items),
                                      M.MAV_MISSION_TYPE_MISSION)
        kinds = ("MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK")
        while True:
            msg = self._pump(timeout, lambda m: m.get_type() in kinds)
            if msg is None:
                raise FlightError("Görev yüklenemedi: otopilot yanıt vermedi.")
            if msg.get_type() == "MISSION_ACK":
                if msg.type != M.MAV_MISSION_ACCEPTED:
                    raise FlightError(f"Görev reddedildi (sonuç {msg.type}).")
                return
            command, lat, lon, alt = items[msg.seq]
            master.mav.mission_item_int_send(
                master.target_system, master.target_component, msg.seq,
                M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, command, 0, 1, 0, 0, 0, 0,
                round(lat * 1e7), round(lon * 1e7), alt, M.MAV_MISSION_TYPE_MISSION)

    def land(self):
        """Ev noktasına AUTO iniş; disarm (ya da `inis_zaman_asimi_s`) olana kadar bekler.

        Ctrl+C beklemeyi keser; uçak otopilotta inmeye devam eder.
        """
        self._stop_thread()
        state = self.snapshot()
        if not state.armed:
            LOG.info("Uçak zaten disarm; iniş gerekmiyor.")
            return
        home_lat, home_lon = self._home_position()
        runway = self.runway_deg if self.runway_deg is not None else self.cfg["inis_yon_deg"]
        self.upload_mission(landing_mission(home_lat, home_lon, runway, self.cfg))
        self.set_mode(MODE_AUTO)
        self._command(M.MAV_CMD_MISSION_START, 0, 0)
        LOG.info("İniş: AUTO | pist yönü %.0f° | yaklaşma %d m'den %d m'de | disarm bekleniyor...",
                 runway, self.cfg["inis_yaklasma_m"], self.cfg["inis_yaklasma_irtifa_m"])
        deadline = self.clock() + self.cfg["inis_zaman_asimi_s"]
        next_log = self.clock()
        next_heartbeat = self.clock()
        while self.snapshot().armed:
            now = self.clock()
            if now > deadline:
                LOG.warning("İniş %d sn'de bitmedi; bekleme bırakıldı (uçak AUTO'da).",
                            self.cfg["inis_zaman_asimi_s"])
                return
            if now >= next_heartbeat:
                self.send_heartbeat()
                next_heartbeat += 1
            if now >= next_log:
                state = self.snapshot()
                LOG.info("İniş: %s %s m", state.mode_name,
                         "?" if state.alt_m is None else f"{state.alt_m:.0f}")
                next_log += 5
            self._pump(0.5)
        LOG.info("İniş tamamlandı: uçak disarm.")

    def close(self):
        if self._stop_thread():
            state = self.snapshot()
            if state.mode == MODE_GUIDED and state.alt_m is not None:
                # Son açı komutunu 3 sn tutmak yerine hemen nokta etrafında dönmeye geç.
                self.send_reposition(state.lat, state.lon, self.cfg["guvenli_irtifa_m"])
                LOG.info("Komut gönderimi durdu; uçak %.0f m'de nokta etrafında dönüyor.",
                         self.cfg["guvenli_irtifa_m"])
        if self.min_alt is not None:
            LOG.info("GUIDED boyunca en düşük irtifa: %.1f m (sınır %d m) | kayıt: %s",
                     self.min_alt, self.cfg["min_irtifa_m"], self.log_path)
            self.min_alt = None
        if self.master is not None:
            self.master.close()
            self.master = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
