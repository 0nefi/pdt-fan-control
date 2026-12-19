# ------------------------------------------------------------
# IR camera logger with closed-loop control of the part-cooling fan
# Reads the TOPDON TC001 Plus, measures the PDT as the hottest valid pixel
# in a box below the nozzle and sets the fan PWM with a PI controller.
# Run: python ir_logger.py --device 2 --port COM4 --setpoint 140
# ------------------------------------------------------------

import csv
import datetime
import argparse
import os
import sys
import time
from collections import deque

os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import cv2
import numpy as np

# --- Calibration and display settings ---
CALIB_OFFSET = 0
CALIB_SCALE = 1
STANDARD_EMISSIVITY = 0.95
CENTER_POINT_EMISSIVITY = 0.5
FREQUENCY = 25
MAIN_SCALE = 3
ZOOM_RECT = (111, 97, 24, 24)
ZOOM_SCALE = 16
INITIAL_CENTER_POINT = (93, 103)
PLOT_MIN_TEMP = 30
PLOT_MAX_TEMP = 300

# --- Filtering of the measuring points ---
POINT_MIN_TEMP = None
POINT_MAX_TEMP = None
POINT_MAX_DEV = None
POINT_DROP_MODE = "any"
MIN_VALID_POINTS = 3
CTRL_HOLD_TIME = 2.0
PIXEL_POINTS = [
    (99, 109),
    (99, 110),
    (98, 111),
    (97, 112),
    (96, 112),
    (95, 112),
    (94, 112),
    (93, 112),
    (92, 112),
    (91, 112),
    (90, 111),
    (89, 110),
    (89, 109),
]

SAMPLE_COLORS = [
    (0, 140, 255),
    (255, 220, 0),
    (0, 200, 0),
    (255, 70, 70),
    (180, 0, 255),
    (255, 180, 120),
    (120, 255, 220),
    (255, 120, 220),
]

center_history = deque(maxlen=20000)


# --- Measuring box below the nozzle ---
BOX_BELOW = 5
BOX_HALF_W = 5
BOX_HALF_H = 6
BOX_MIN_DIST = 5
BOX_W_MAX = 40
BOX_DOWN_MAX = 20
# --- Logging ---
LOG_MIN_TEMP = 135
BOX_ZOOM_MARGIN = 20
BOX_TOP = 3


# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------
# Emissivity correction (Stefan-Boltzmann, in kelvin)
def emissivity_correct(t_c, eps):
    return (t_c + 273.15) / (eps ** 0.25) - 273.15


# Measuring points on an arc below the nozzle
def make_arc(cx, cy, radius, n=13):
    pts = []
    for i in range(n):
        a = np.radians(15 + 150 * i / (n - 1))
        p = (int(round(cx + radius * np.cos(a))), int(round(cy + radius * np.sin(a))))
        if p not in pts:
            pts.append(p)
    return pts


# Measuring points on a line along the layer
def make_layer_line(cx, cy, half_width=14, gap=3):
    return [(x, int(cy)) for x in range(int(cx) - half_width, int(cx) + half_width + 1) if abs(x - int(cx)) > gap]


def get_sample_color(index):
    return SAMPLE_COLORS[index % len(SAMPLE_COLORS)]


def clamp_rect(image_shape, rect):
    height, width = image_shape[:2]
    x, y, w, h = rect

    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


def summarize_pixel_points(pixel_points, max_items=8):
    items = [f"P{idx}" for idx, _ in enumerate(pixel_points[:max_items])]
    if len(pixel_points) > max_items:
        items.append("...")
    return ", ".join(items)


# --- PDT tracking (pre-deposition layer temperature) ---
PDT_N_POINTS = 42
PDT_HOLD_TIME = 1.0


# Finds the PDT point in the direction of travel
class PDTTracker:
    def __init__(self, radius=3, y_offset=0, blue_lim=30, block_angle=270.0,
                 min_move=1.0, max_move=None, avg=0, min_temp=None, dir_frames=3):
        self.radius = radius
        self.dir_frames = max(1, int(dir_frames))
        self.history = deque(maxlen=self.dir_frames + 1)
        self.y_offset = y_offset
        self.blue_lim = blue_lim
        self.block_angle = block_angle
        self.min_move = min_move
        self.max_move = max_move
        self.avg = avg
        self.min_temp = min_temp
        self.prev = None
        self.direction = None

    def blocked(self, angle):
        diff = (np.degrees(angle) - self.block_angle + 180.0) % 360.0 - 180.0
        return abs(diff) <= self.blue_lim

    def _sample(self, temps, x, y):
        height, width = temps.shape[:2]
        xi = int(np.clip(round(x), 0, width - 1))
        yi = int(np.clip(round(y), 0, height - 1))
        if self.avg <= 0:
            return float(temps[yi, xi]), xi, yi
        n = self.avg
        patch = temps[max(0, yi - n) : yi + n + 1, max(0, xi - n) : xi + n + 1]
        return float(np.mean(patch)), xi, yi

    def update(self, temps, hot=None):
        height, width = temps.shape[:2]
        if hot is None:
            hot_y, hot_x = np.unravel_index(np.argmax(temps), temps.shape[:2])
            hx, hy = float(hot_x), float(hot_y)
        else:
            hx, hy = float(hot[0]), float(hot[1])
            hot_x = int(np.clip(round(hx), 0, width - 1))
            hot_y = int(np.clip(round(hy), 0, height - 1))
        cx, cy = hx, hy + self.y_offset

        moved, step = False, 0.0
        if self.prev is not None:
            step = float(np.hypot(cx - self.prev[0], cy - self.prev[1]))
        self.history.append((cx, cy))
        if len(self.history) >= 2:
            dx = cx - self.history[0][0]
            dy = cy - self.history[0][1]
            if np.hypot(dx, dy) >= self.min_move * (len(self.history) - 1):
                self.direction = float(np.arctan2(dy, dx))
                moved = True
        self.prev = (cx, cy)

        angles = np.arange(PDT_N_POINTS) * 2 * np.pi / PDT_N_POINTS
        res = {
            "hot_x": int(hot_x), "hot_y": int(hot_y), "hot_temp": float(temps[hot_y, hot_x]),
            "cx": cx, "cy": cy, "step": step, "angles": angles,
            "px": cx + self.radius * np.cos(angles), "py": cy + self.radius * np.sin(angles),
            "idx": None, "temp": np.nan, "x": None, "y": None, "valid": False, "reason": "no direction",
        }
        if self.direction is None:
            return res

        idx = int(round(self.direction / (2 * np.pi / PDT_N_POINTS))) % PDT_N_POINTS
        res["idx"] = idx
        res["temp"], res["x"], res["y"] = self._sample(temps, res["px"][idx], res["py"][idx])
        if self.blocked(angles[idx]):
            res["reason"] = "blocked"
        elif self.max_move is not None and step > self.max_move:
            res["reason"] = "travel"
        elif not moved:
            res["reason"] = "not moving"
        elif self.min_temp is not None and res["temp"] < self.min_temp:
            res["reason"] = "off part"
        else:
            res["valid"], res["reason"] = True, "ok"
        return res


# --- Automatic tracking of the nozzle tip ---
# Follows the nozzle tip from frame to frame
class NozzleTracker:

    def __init__(self, search_radius=15, min_temp=150.0, delta=5.0, alpha=0.7,
                 max_step=4.0, hysteresis=0.6, lost_frames_full_search=25, fixed_window=False,
                 window_up=None, axes="xy"):
        self.search_radius = int(search_radius)
        self.fixed_window = bool(fixed_window)
        self.window_up = None if window_up is None else int(window_up)
        self.axes = axes
        self.min_temp = float(min_temp)
        self.delta = float(delta)
        self.alpha = float(alpha)
        self.max_step = float(max_step)
        self.hysteresis = float(hysteresis)
        self.lost_frames_full_search = int(lost_frames_full_search)
        self.reset()

    def reset(self):
        self.anchor_hot = None
        self.anchor_center = None
        self.anchor_points = None
        self.hot_est = None
        self.offset_int = (0, 0)
        self.lost = 0
        self.state = "OFF"
        self.hot_temp = np.nan
        self.window_center = None

    # Centroid of the hottest pixels around the nozzle
    def locate(self, temps, around, radius, up=None):
        height, width = temps.shape[:2]
        if around is None:
            x0, y0, x1, y1 = 0, 0, width, height
        else:
            ax, ay = int(round(around[0])), int(round(around[1]))
            x0, x1 = max(0, ax - radius), min(width, ax + radius + 1)
            y0, y1 = max(0, ay - (radius if up is None else up)), min(height, ay + radius + 1)
        roi = temps[y0:y1, x0:x1]
        if roi.size == 0:
            return None, np.nan
        t_max = float(np.max(roi))
        if not np.isfinite(t_max) or t_max < self.min_temp:
            return None, t_max
        weights = np.clip(roi - (t_max - self.delta), 0.0, None)
        total = float(weights.sum())
        if total <= 0:
            iy, ix = np.unravel_index(np.argmax(roi), roi.shape)
            return (float(x0 + ix), float(y0 + iy)), t_max
        ys, xs = np.mgrid[y0:y1, x0:x1]
        return (float((weights * xs).sum() / total), float((weights * ys).sum() / total)), t_max

    # Sets the current nozzle position as reference
    def start(self, temps, center, points):
        if self.fixed_window:
            self.window_center = (float(center[0]), float(center[1]))
            found, t_max = self.locate(temps, self.window_center, self.search_radius, self.window_up)
        else:
            found, t_max = self.locate(temps, center, self.search_radius * 2)
            if found is None:
                found, t_max = self.locate(temps, None, 0)
        self.hot_temp = t_max
        if found is None:
            self.state = "SEARCH"
            return False
        self.anchor_hot = found
        self.hot_est = found
        self.anchor_center = tuple(center)
        self.anchor_points = list(points)
        self.offset_int = (0, 0)
        self.lost = 0
        self.state = "OK"
        print(f"Auto-senter startet: varmeste ved ({found[0]:.1f}, {found[1]:.1f}), {t_max:.1f} C"
              + (f", fast soekeomraade +-{self.search_radius} px rundt ({center[0]}, {center[1]})" if self.fixed_window else ""))
        return True

    # New centre and points from the nozzle movement
    def update(self, temps):
        if self.anchor_hot is None:
            return None

        radius = self.search_radius
        if self.fixed_window:
            around = self.window_center
        else:
            around = self.hot_est
            if self.lost >= self.lost_frames_full_search:
                around = None
        found, t_max = self.locate(temps, around, radius, self.window_up if self.fixed_window else None)
        self.hot_temp = t_max

        if found is None:
            self.lost += 1
            self.state = "LOST"
        else:
            if self.lost >= self.lost_frames_full_search and not self.fixed_window:
                self.hot_est = found
            else:
                dx, dy = found[0] - self.hot_est[0], found[1] - self.hot_est[1]
                step = float(np.hypot(dx, dy))
                if step > self.max_step:
                    dx, dy = dx * self.max_step / step, dy * self.max_step / step
                self.hot_est = (self.hot_est[0] + self.alpha * dx, self.hot_est[1] + self.alpha * dy)
            self.lost = 0
            self.state = "OK"

        fx = self.hot_est[0] - self.anchor_hot[0]
        fy = self.hot_est[1] - self.anchor_hot[1]
        if self.fixed_window:
            fx = float(np.clip(fx, -self.search_radius, self.search_radius))
            fy = float(np.clip(fy, -self.search_radius, self.search_radius))
        if self.axes == "y":
            fx = 0.0
        ox, oy = self.offset_int
        if abs(fx - ox) > self.hysteresis:
            ox = int(round(fx))
        if abs(fy - oy) > self.hysteresis:
            oy = int(round(fy))
        self.offset_int = (ox, oy)

        center = (self.anchor_center[0] + ox, self.anchor_center[1] + oy)
        points = [(x + ox, y + oy) for x, y in self.anchor_points]
        return center, points


KEY_LEFT = 2424832
KEY_UP = 2490368
KEY_RIGHT = 2555904
KEY_DOWN = 2621440


# ------------------------------------------------------------
# Fan control (PI controller, Arduino over serial)
# ------------------------------------------------------------
class FanController:

    def __init__(self, port, baud=115200, setpoint=170.0, kp=5.0, ki=0.5, fan_min=0, send_interval=0.04):
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError(
                "pyserial mangler. Installer med: python -m pip install pyserial"
            ) from exc

        self.ser = serial.Serial(port, baud, timeout=0)
        print(f"Aapnet seriellport {port} @ {baud}. Venter paa at Arduino starter...")
        time.sleep(2.0)
        self.ser.reset_input_buffer()

        self.setpoint = float(setpoint)
        self.kp = float(kp)
        self.ki = float(ki)
        self.fan_min = int(fan_min)
        self.send_interval = send_interval

        self.auto = True
        self.manual_pwm = 0
        self.pwm = 0
        self.integral = 0.0
        self.last_update = None
        self.last_send = 0.0

    # PI step: new PWM (0-255) from the measured temperature
    def update(self, measured_temp):
        now = time.time()
        dt = 0.0 if self.last_update is None else min(now - self.last_update, 0.5)
        self.last_update = now

        if not self.auto:
            self.pwm = int(np.clip(self.manual_pwm, 0, 255))
            return self.pwm

        error = measured_temp - self.setpoint
        p_term = self.kp * error
        new_integral = self.integral + self.ki * error * dt
        u = p_term + new_integral

        if 0.0 <= u <= 255.0 or (u > 255.0 and error < 0) or (u < 0.0 and error > 0):
            self.integral = float(np.clip(new_integral, 0.0, 255.0))

        u = float(np.clip(p_term + self.integral, 0.0, 255.0))
        pwm = int(round(u))
        if 0 < pwm < self.fan_min:
            pwm = self.fan_min
        self.pwm = pwm
        return pwm

    # Sends F<pwm> to the Arduino
    def send(self, pwm=None):
        now = time.time()
        if now - self.last_send < self.send_interval:
            return
        self.last_send = now
        value = self.pwm if pwm is None else int(pwm)
        self.ser.write(f"F{value}\n".encode("ascii"))

    # Prints messages from the Arduino
    def read_messages(self):
        if self.ser.in_waiting:
            text = self.ser.read(self.ser.in_waiting).decode("ascii", errors="ignore")
            for line in text.splitlines():
                if line.strip():
                    print(f"[Arduino] {line.strip()}")

    def toggle_mode(self):
        self.auto = not self.auto
        if not self.auto:
            self.manual_pwm = self.pwm
        else:
            self.integral = float(np.clip(self.pwm, 0, 255))
        print(f"Viftestyring: {'AUTO' if self.auto else 'MANUELL'}")

    # Arrow keys change setpoint or PWM
    def adjust(self, direction, fine=False):
        if self.auto:
            self.setpoint += (1.0 if fine else 5.0) * direction
            print(f"Settpunkt: {self.setpoint:.1f} C")
        else:
            step = 5 if fine else 25
            self.manual_pwm = int(np.clip(self.manual_pwm + step * direction, 0, 255))
            print(f"Manuell PWM: {self.manual_pwm}")

    def close(self):
        try:
            self.ser.write(b"F0\n")
            self.ser.flush()
            self.ser.close()
            print("Vifte satt til 0 og seriellport lukket.")
        except Exception as exc:
            print(f"Kunne ikke lukke seriellport ryddig: {exc}")


# ------------------------------------------------------------
# Camera logger
# ------------------------------------------------------------
class IRCameraLogger:
    def __init__(self, session_folder, device=0, backend=cv2.CAP_MSMF, scale=MAIN_SCALE, colormap=cv2.COLORMAP_INFERNO):
        self.session_folder = session_folder
        self.csv_filename = os.path.join(session_folder, "camera_data.csv")

        self.device = device
        self.backend = backend
        self.scale = scale
        self.colormap = colormap

        self.csv_rows = []
        self.recording = False
        self.record_video = False
        self.video_writer = None
        self.video_filename = None
        self.video_fps = 25.0
        self.video_start_time = None
        self.csv_interval_ms = int(1000 / FREQUENCY)
        self.emissivity = STANDARD_EMISSIVITY
        self.center_point_emissivity = CENTER_POINT_EMISSIVITY
        self.center_position = INITIAL_CENTER_POINT
        self.pixel_points = list(PIXEL_POINTS)
        self.layer_line = None
        self.home_center = INITIAL_CENTER_POINT
        self.home_points = list(PIXEL_POINTS)
        self._pending_click = None
        self.box_offset = None
        self.box_pos = None
        self.home_box_pos = None
        self.cross_temp = np.nan
        self.log_min_temp = LOG_MIN_TEMP
        self.log_paused = False
        self.log_skipped = 0
        self.box_half_w = BOX_HALF_W
        self.box_half_h = BOX_HALF_H
        self.box_min_dist = BOX_MIN_DIST
        self.box_top = BOX_TOP
        self.box_temp = np.nan
        self.box_left = np.nan
        self.box_right = np.nan
        self.box_cold = np.nan
        self.box_hot = None
        self.box_rect = None
        self.box_left_pts = []
        self.box_right_pts = []
        self.layer_left = np.nan
        self.layer_right = np.nan
        self.measured_point_count = len(self.pixel_points)
        self.last_csv_time = 0
        self.stop_flag = False
        self.latest_center_temp = None
        self.history = deque(maxlen=FREQUENCY * 120)
        self.plot_seconds = 60
        self.window_name = "TC001"
        self.tag = ""
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.fan = None
        self.control_source = "mean"
        self._warned_no_temp = False
        self.pdt = None
        self.pdt_result = None
        self.pdt_last_valid = np.nan
        self.pdt_last_valid_time = 0.0
        self.pdt_hold_time = PDT_HOLD_TIME
        self.nozzle = NozzleTracker(search_radius=4, min_temp=100.0, fixed_window=True, window_up=0, axes="y")
        self.auto_center = False
        self._auto_center_pending = False
        self.point_min_temp = POINT_MIN_TEMP
        self.point_max_temp = POINT_MAX_TEMP
        self.point_max_dev = POINT_MAX_DEV
        self.point_drop_mode = POINT_DROP_MODE
        self.min_valid_points = MIN_VALID_POINTS
        self.ctrl_hold_time = CTRL_HOLD_TIME
        self.ctrl_points_used = 0
        self.ctrl_last_valid_time = 0.0
        self.ctrl_state = "OK"
        self.csv_stamp = None
        self._csv_handle = None
        self._csv_writer = None
        self._csv_t0 = None
        self.raw_every = 0
        self._raw_frame_counter = 0
        self._raw_dir = None
        self.csv_with_video = True
        self._csv_from_video = False
        self.csv_format = "no"
        self.write_xlsx = True

    # Runs until Q/ESC or the window is closed
    def run(self):
        os.makedirs(self.session_folder, exist_ok=True)
        try:
            self._run()
        except KeyboardInterrupt:
            print("Ctrl+C mottatt, avslutter...")
        finally:
            self.shutdown()

    def set_tag(self, tag):
        self.tag = (tag or "").strip()
        self.window_name = f"TC001 {self.tag}" if self.tag else "TC001"

    def _tag_part(self):
        return f"_{self.tag}" if getattr(self, "tag", "") else ""

    def _prefix(self):
        return f"tc001{self._tag_part()}"

    def _new_stamp(self):
        return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # ------------------------------------------------------------
    # Recording (CSV, raw frames, video)
    # ------------------------------------------------------------
    def start_recording(self, stamp=None):
        if not self.recording:
            self.csv_stamp = stamp or self._new_stamp()
            self.csv_rows.clear()
            self._csv_handle = None
            self._raw_frame_counter = 0
            self._raw_dir = None
            center_history.clear()
            self.last_csv_time = 0
            self.log_skipped = 0
            self.recording = True
            print(f"IR CSV recording started ({self._prefix()}_{self.csv_stamp}.csv i {self.session_folder}).")

    # Saves the temperature image as 16-bit PNG
    def _save_raw_frame(self, raw_temps, ts):
        try:
            if self._raw_dir is None:
                self._raw_dir = os.path.join(self.session_folder, f"raw{self._tag_part()}_{self.csv_stamp}")
                os.makedirs(self._raw_dir, exist_ok=True)
                with open(os.path.join(self._raw_dir, "labels_auto.csv"), "w", newline="") as handle:
                    csv.writer(handle).writerow(
                        ["filename", "timestamp_ms", "x", "y", "label_source", "nozzle_temp"])
            name = f"frame_{self._raw_frame_counter:06d}.png"
            png = np.clip(np.round((raw_temps + 273.15) * 64.0), 0, 65535).astype(np.uint16)
            cv2.imwrite(os.path.join(self._raw_dir, name), png)

            if self.auto_center and self.nozzle.hot_est is not None and self.nozzle.state == "OK":
                x, y = self.nozzle.hot_est
                source = "auto_center"
            else:
                y, x = np.unravel_index(np.argmax(raw_temps), raw_temps.shape[:2])
                source = "hottest_pixel"
            t_noz = float(raw_temps[int(round(y)), int(round(x))])
            with open(os.path.join(self._raw_dir, "labels_auto.csv"), "a", newline="") as handle:
                csv.writer(handle).writerow([name, ts, f"{x:.2f}", f"{y:.2f}", source, f"{t_noz:.2f}"])
        except OSError as exc:
            print(f"Kunne ikke lagre raa bilde: {exc}")

    def stop_recording(self):
        if self.recording:
            if self._raw_dir is not None:
                print(f"Raa bilder lagret i: {self._raw_dir} ({self._raw_frame_counter} bilder sett)")
            self._save_csv()
            self.recording = False
            self._csv_from_video = False
            print(f"IR CSV recording stopped. {self.log_skipped} rader hoppet over (krysset under {self.log_min_temp} C).")

    def set_auto_center(self, enabled):
        self.auto_center = enabled
        self.nozzle.reset()
        self._auto_center_pending = enabled
        if enabled:
            print("Auto-senter PAA: senter og maalepunkter foelger dysen.")
        else:
            print(f"Auto-senter AV: posisjonene blir staaende ved {self.center_position}.")

    # Moves the measuring box (mouse click)
    def set_measure_position(self, x, y):
        x, y = int(x), int(y)
        if self.box_offset is not None:
            self.set_box_pos(x, y)
            print(f"Boks flyttet til ({x}, {y})")
            return
        if self.layer_line is not None:
            self.pixel_points = make_layer_line(x, y, **self.layer_line)
        else:
            dx, dy = x - self.center_position[0], y - self.center_position[1]
            self.pixel_points = [(px + dx, py + dy) for px, py in self.pixel_points]
        self.center_position = (x, y)
        if self.auto_center:
            self.set_auto_center(True)
        print(f"Maalepunkter flyttet: senter ({x}, {y})"
              + (f", linje x {x - self.layer_line['half_width']}..{x + self.layer_line['half_width']}" if self.layer_line else ""))

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.scale_x > 0 and self.scale_y > 0:
            tx, ty = int(x / self.scale_x), int(y / self.scale_y)
            if 0 <= tx < 192 and 0 <= ty < 256:
                self._pending_click = (tx, ty)

    def layer_sides(self, samples):
        cx = self.center_position[0]
        left = [s["temp"] for s in samples if s.get("used", True) and s["in_bounds"] and s["x"] < cx and np.isfinite(s["temp"])]
        right = [s["temp"] for s in samples if s.get("used", True) and s["in_bounds"] and s["x"] > cx and np.isfinite(s["temp"])]
        return (float(np.mean(left)) if left else np.nan), (float(np.mean(right)) if right else np.nan)

    def set_box_pos(self, x, y):
        self.box_pos = (int(np.clip(x, 0, 191)), int(np.clip(y, 0, 255)))
        try:
            cv2.setTrackbarPos("Boks X", self.window_name, self.box_pos[0])
            cv2.setTrackbarPos("Boks Y", self.window_name, self.box_pos[1])
        except cv2.error:
            pass

    def reset_positions(self):
        if self.home_box_pos is not None:
            self.set_box_pos(*self.home_box_pos)
            print(f"Boks tilbakestilt til {self.home_box_pos}.")

    def toggle_recording(self):
        if self.recording:
            self.stop_recording()
        else:
            self.start_recording()

    def start_video(self):
        if not self.record_video:
            if self.recording:
                ts_str = self.csv_stamp
            else:
                ts_str = self._new_stamp()
                if self.csv_with_video:
                    self.start_recording(stamp=ts_str)
                    self._csv_from_video = True
            self.video_filename = os.path.join(self.session_folder, f"{self._prefix()}_video_{ts_str}.avi")
            self.video_writer = None
            self.record_video = True
            self.video_start_time = time.time()
            print(f"Video recording started: {self.video_filename}")

    def stop_video(self):
        if self.record_video:
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            self.record_video = False
            self.video_start_time = None
            print("Video saved successfully.")
            if self._csv_from_video:
                self.stop_recording()

    def shutdown(self):
        print("Shutting down IR camera...")
        self.stop_flag = True

        if self.recording:
            self.stop_recording()
        if self.record_video:
            self.stop_video()
        if self.fan is not None:
            self.fan.close()
            self.fan = None

    # ------------------------------------------------------------
    # Temperature measurement
    # ------------------------------------------------------------
    # Raw thermal data -> degrees Celsius
    def decode_temperatures(self, thermal):
        lo = thermal[..., 0].astype(np.int32)
        hi = thermal[..., 1].astype(np.int32)
        raw = lo + (hi << 8)
        temps = (raw / 64.0) - 273.15
        return temps * CALIB_SCALE + CALIB_OFFSET

    def sample_custom_pixels(self, temps):
        height, width = temps.shape[:2]
        samples = []
        for index, (x, y) in enumerate(self.pixel_points):
            in_bounds = 0 <= x < width and 0 <= y < height
            samples.append(
                {
                    "index": index,
                    "label": f"P{index}",
                    "x": int(x),
                    "y": int(y),
                    "in_bounds": in_bounds,
                    "temp": float(temps[y, x]) if in_bounds else np.nan,
                    "color": get_sample_color(index),
                }
            )

        return samples

    # Marks which measuring points are valid for control
    def filter_samples(self, samples):
        for s in samples:
            t = s["temp"]
            if not s["in_bounds"] or not np.isfinite(t):
                s["valid"], s["drop_reason"] = False, "nan"
            elif self.point_min_temp is not None and t < self.point_min_temp:
                s["valid"], s["drop_reason"] = False, "low"
            elif self.point_max_temp is not None and t > self.point_max_temp:
                s["valid"], s["drop_reason"] = False, "high"
            else:
                s["valid"], s["drop_reason"] = True, ""

        if self.point_max_dev is not None:
            ok = [s["temp"] for s in samples if s["valid"]]
            if len(ok) >= 3:
                median = float(np.median(ok))
                for s in samples:
                    if s["valid"] and abs(s["temp"] - median) > self.point_max_dev:
                        s["valid"], s["drop_reason"] = False, "dev"

        if self.point_drop_mode == "edges":
            valid_idx = [i for i, s in enumerate(samples) if s["valid"]]
            first, last = (valid_idx[0], valid_idx[-1]) if valid_idx else (len(samples), -1)
            for i, s in enumerate(samples):
                s["used"] = first <= i <= last and s["in_bounds"] and np.isfinite(s["temp"])
        else:
            for s in samples:
                s["used"] = s["valid"]

        self.ctrl_points_used = sum(1 for s in samples if s["used"])
        return samples

    def box_center(self):
        if self.box_offset is None:
            return None
        return self.box_pos

    # Pixels too close to or above the nozzle tip
    def excluded(self, x, y):
        if self.box_min_dist <= 0:
            return np.zeros(np.broadcast(x, y).shape, bool) if np.ndim(x) else False
        cx, cy = self.center_position
        return (y <= cy) | (np.hypot(x - cx, y - cy) < self.box_min_dist)

    # Hottest valid pixel in the box (PDT)
    def measure_box(self, temps):
        self.box_left_pts, self.box_right_pts = [], []
        self.box_left = self.box_right = self.box_cold = np.nan
        self.cross_temp = np.nan
        bc = self.box_center()
        if bc is None:
            return np.nan, None
        height, width = temps.shape[:2]
        bx, by = int(bc[0]), int(bc[1])
        x0, x1 = max(0, bx - self.box_half_w), min(width, bx + self.box_half_w + 1)
        y0, y1 = max(0, by - self.box_half_h), min(height, by + self.box_half_h + 1)
        self.box_rect = (x0, y0, x1, y1)
        if x1 <= x0 or y1 <= y0:
            return np.nan, None
        roi = temps[y0:y1, x0:x1]
        ys, xs = np.mgrid[y0:y1, x0:x1]
        cx, cy = self.center_position
        ok = np.isfinite(roi) & ~self.excluded(xs, ys)
        if not ok.any():
            return np.nan, None
        vals, vx, vy = roi[ok], xs[ok], ys[ok]
        order = np.argsort(vals)[::-1]
        top = vals[order[: max(1, self.box_top)]]
        i = order[0]
        self.cross_temp = float(vals[i])

        def side_top(mask):
            v, px, py = vals[mask], vx[mask], vy[mask]
            if v.size == 0:
                return np.nan, []
            idx = np.argsort(v)[::-1][: max(1, self.box_top)]
            return float(np.mean(v[idx])), [(int(px[j]), int(py[j])) for j in idx]

        self.box_left, self.box_left_pts = side_top(vx < cx)
        self.box_right, self.box_right_pts = side_top(vx > cx)
        sides = [t for t in (self.box_left, self.box_right) if np.isfinite(t)]
        self.box_cold = min(sides) if sides else np.nan
        return float(np.mean(top)), (int(vx[i]), int(vy[i]))

    # Temperature used by the controller
    def compute_control_temp(self, samples, center_temp):
        if self.control_source == "center":
            return center_temp
        if self.control_source == "kryss":
            return self.cross_temp
        if self.control_source == "box":
            return self.box_temp
        if self.control_source == "boxcold":
            return self.box_cold
        if self.control_source == "pdt":
            if time.time() - self.pdt_last_valid_time <= self.pdt_hold_time:
                return self.pdt_last_valid
            return np.nan
        temps = np.array([s["temp"] for s in samples if s.get("used", s["in_bounds"])], dtype=float)
        temps = temps[np.isfinite(temps)]
        if temps.size < max(1, self.min_valid_points):
            return np.nan
        return float(np.max(temps)) if self.control_source == "max" else float(np.mean(temps))

    # ------------------------------------------------------------
    # CSV and Excel output
    # ------------------------------------------------------------
    @staticmethod
    def _to_number(cell):
        if cell is None or cell == "":
            return None
        if isinstance(cell, (bool, np.bool_)):
            return int(cell)
        if isinstance(cell, (int, np.integer)):
            return int(cell)
        if isinstance(cell, (float, np.floating)):
            return float(cell) if np.isfinite(cell) else None
        try:
            return int(cell)
        except (TypeError, ValueError):
            pass
        try:
            value = float(cell)
            return value if np.isfinite(value) else None
        except (TypeError, ValueError):
            return str(cell)

    BASE_HEADERS = ["timestamp_ms", "kryss_temp", "kryss_x", "kryss_y", "control_temp", "setpoint", "fan_pwm",
                    "fan_mode", "ctrl_state", "boks_x", "boks_y", "boks_bredde", "boks_hoyde", "min_avstand"]

    def _headers(self, row_len):
        base = self.BASE_HEADERS
        return base[:1] + ["tid_s"] + base[1:]

    def _convert_row(self, raw, t0):
        vals = [self._to_number(c) for c in raw]
        tid_s = round((float(raw[0]) - t0) / 1000.0, 3)
        return vals[:1] + [tid_s] + vals[1:]

    def _build_table(self):
        t0 = float(self.csv_rows[0][0])
        return self._headers(len(self.csv_rows[0])), [self._convert_row(r, t0) for r in self.csv_rows]

    def _fmt_cell(self, v):
        if v is None:
            return ""
        if self.csv_format == "no" and isinstance(v, float):
            return str(v).replace(".", ",")
        return str(v)

    # Writes each row at once (safe if the program crashes)
    def _append_csv_row(self, raw):
        self.csv_rows.append(raw)
        try:
            if self._csv_handle is None:
                os.makedirs(self.session_folder, exist_ok=True)
                fname = os.path.join(self.session_folder, f"{self._prefix()}_{self.csv_stamp}.csv")
                self._csv_handle = open(fname, "w", newline="", encoding="utf-8-sig")
                delimiter = ";" if self.csv_format == "no" else ","
                self._csv_writer = csv.writer(self._csv_handle, delimiter=delimiter)
                self._csv_writer.writerow(self._headers(len(raw)))
                self._csv_t0 = float(raw[0])
                self.csv_filename = fname
            self._csv_writer.writerow([self._fmt_cell(v) for v in self._convert_row(raw, self._csv_t0)])
            if len(self.csv_rows) % FREQUENCY == 0:
                self._csv_handle.flush()
        except OSError as exc:
            print(f"Kunne ikke skrive CSV-rad: {exc}")

    # Closes the CSV and makes the Excel file
    def _save_csv(self):
        if self._csv_handle is not None:
            self._csv_handle.close()
            self._csv_handle = None
            print(f"CSV saved: {self.csv_filename}")
        if not self.csv_rows:
            return
        if self.write_xlsx:
            stamp = self.csv_stamp or self._new_stamp()
            headers, rows = self._build_table()
            self._save_xlsx(os.path.join(self.session_folder, f"{self._prefix()}_{stamp}.xlsx"), headers, rows)
        self.csv_rows.clear()

    # Excel file with data and a temperature plot
    def _save_xlsx(self, fname, headers, rows):
        try:
            from openpyxl import Workbook
            from openpyxl.chart import Reference, ScatterChart, Series
        except ImportError:
            print("openpyxl mangler, hopper over .xlsx. Installer med: python -m pip install openpyxl")
            return

        wb = Workbook()
        ws = wb.active
        ws.title = "Data"
        ws.append(headers)
        for row in rows:
            ws.append(row)
        ws.freeze_panes = "A2"

        n = len(rows) + 1
        col = {name: headers.index(name) + 1 for name in headers}
        x_ref = Reference(ws, min_col=col["tid_s"], min_row=2, max_row=n)

        chart = ScatterChart()
        chart.title = "Temperatur over tid"
        chart.x_axis.title = "Tid [s]"
        chart.y_axis.title = "Temperatur [C]"
        chart.height, chart.width = 12, 26
        chart.x_axis.delete = False
        chart.y_axis.delete = False

        series_cols = ["kryss_temp"]
        if any(r[col["setpoint"] - 1] is not None for r in rows):
            series_cols.append("setpoint")
        for name in series_cols:
            y_ref = Reference(ws, min_col=col[name], min_row=1, max_row=n)
            s = Series(y_ref, x_ref, title_from_data=True)
            s.marker.symbol = "none"
            s.smooth = False
            chart.series.append(s)

        graph = wb.create_sheet("Graf", 0)
        graph.add_chart(chart, "A1")
        try:
            wb.save(fname)
            print(f"Excel med graf saved: {fname}")
        except PermissionError:
            print(f"Kunne ikke lagre {fname} (er filen aapen i Excel?)")

    # ------------------------------------------------------------
    # Drawing and display
    # ------------------------------------------------------------
    def _ensure_video_writer(self, frame_size):
        if not self.record_video:
            return False

        if self.video_filename is None:
            self.start_video()

        if self.video_writer is None:
            os.makedirs(self.session_folder, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            self.video_writer = cv2.VideoWriter(
                self.video_filename,
                fourcc,
                self.video_fps,
                frame_size,
            )

            if not self.video_writer.isOpened():
                self.video_writer.release()
                self.video_writer = None
                self.record_video = False
                raise RuntimeError(f"Unable to open video writer for {self.video_filename}")

        return True

    def _format_recording_time(self):
        if not self.record_video or self.video_start_time is None:
            return "00:00"

        elapsed = max(0, int(time.time() - self.video_start_time))
        minutes, seconds = divmod(elapsed, 60)
        return f"{minutes:02d}:{seconds:02d}"

    def _draw_overlay_panel(self, image, top_left, bottom_right, alpha=0.6, color=(12, 12, 12)):
        overlay = image.copy()
        cv2.rectangle(overlay, top_left, bottom_right, color, -1)
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
        cv2.rectangle(image, top_left, bottom_right, (80, 80, 80), 1)

    def _fit_text_origin(self, image, text, origin, font, scale, thickness, padding=6):
        height, width = image.shape[:2]
        text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
        text_width, text_height = text_size
        x, y = origin

        x = max(padding, min(x, width - text_width - padding))
        y = max(text_height + padding, min(y, height - baseline - padding))
        return x, y

    def draw_sample_points(self, image, samples, scale_x, scale_y):
        radius = max(2, int(round(min(scale_x, scale_y) / 4)))
        for sample in samples:
            if not sample["in_bounds"]:
                continue
            x = int(round((sample["x"] + 0.5) * scale_x))
            y = int(round((sample["y"] + 0.5) * scale_y))
            if sample.get("used", True):
                cv2.circle(image, (x, y), radius, (235, 235, 235), -1)
            else:
                cv2.circle(image, (x, y), radius + 1, (0, 0, 255), 1)

    def draw_pdt(self, image, res, scale_x, scale_y):
        to_px = lambda x, y: (int(round((x + 0.5) * scale_x)), int(round((y + 0.5) * scale_y)))
        for i, (angle, x, y) in enumerate(zip(res["angles"], res["px"], res["py"])):
            if i == res["idx"]:
                continue
            color = (255, 120, 0) if self.pdt.blocked(angle) else (200, 200, 200)
            cv2.circle(image, to_px(x, y), 2, color, -1)
        if res["idx"] is not None:
            i = res["idx"]
            cv2.circle(image, to_px(res["px"][i], res["py"][i]), 4, (0, 255, 0), -1)
        cv2.drawMarker(image, to_px(res["hot_x"], res["hot_y"]), (0, 0, 255), cv2.MARKER_CROSS, 12, 1)

    def build_zoom_view(self, image, rect, zoom_scale, center_point=None, samples=None):
        x, y, w, h = clamp_rect(image.shape, rect)
        crop = image[y : y + h, x : x + w]
        zoomed = cv2.resize(crop, (w * zoom_scale, h * zoom_scale), interpolation=cv2.INTER_NEAREST)

        if samples is not None:
            for sample in samples:
                if not sample["in_bounds"]:
                    continue
                x_pt = sample["x"]
                y_pt = sample["y"]
                if x <= x_pt < x + w and y <= y_pt < y + h:
                    px = int((x_pt - x + 0.5) * zoom_scale)
                    py = int((y_pt - y + 0.5) * zoom_scale)
                    cv2.circle(zoomed, (px, py), max(3, zoom_scale // 4), sample["color"], -1)
                    label_origin = self._fit_text_origin(
                        zoomed,
                        sample["label"],
                        (px + 4, py - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        1,
                    )
                    cv2.putText(
                        zoomed,
                        sample["label"],
                        label_origin,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        sample["color"],
                        1,
                    )

        if center_point is not None:
            cx, cy = center_point
            if x <= cx < x + w and y <= cy < y + h:
                px = int((cx - x + 0.5) * zoom_scale)
                py = int((cy - y + 0.5) * zoom_scale)
                cv2.circle(zoomed, (px, py), max(4, zoom_scale // 3), (0, 0, 255), -1)

        for px in range(0, zoomed.shape[1] + 1, zoom_scale):
            cv2.line(zoomed, (px, 0), (px, zoomed.shape[0]), (255, 255, 255), 1)
        for py in range(0, zoomed.shape[0] + 1, zoom_scale):
            cv2.line(zoomed, (0, py), (zoomed.shape[1], py), (255, 255, 255), 1)

        cv2.rectangle(zoomed, (0, 0), (zoomed.shape[1] - 1, zoomed.shape[0] - 1), (0, 255, 255), 2)
        return zoomed, (x, y, w, h)

    # Enlarged view of the box
    def draw_box_zoom(self, temps, width, max_height, margin=BOX_ZOOM_MARGIN):
        title_h, bar_h, pad = 44, 66, 14
        if self.box_rect is None:
            return np.zeros((min(max_height, 200), width, 3), np.uint8)
        H, W = temps.shape[:2]
        x0, y0, x1, y1 = self.box_rect
        zx0, zy0 = max(0, x0 - margin), max(0, y0 - margin)
        zx1, zy1 = min(W, x1 + margin), min(H, y1 + margin)
        crop = temps[zy0:zy1, zx0:zx1]
        ch, cw = crop.shape[:2]
        s = int(max(1, min((width - 2 * pad) / cw, (max_height - title_h - bar_h) / ch)))
        zoom_h = title_h + ch * s + bar_h
        panel = np.zeros((zoom_h, width, 3), np.uint8)
        cv2.putText(panel, f"Kontrollkamera: boks + {margin} px", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        finite = crop[np.isfinite(crop)]
        cx, cy = self.center_position
        by_, bx_ = np.mgrid[y0:y1, x0:x1]
        bvals = temps[y0:y1, x0:x1]
        bok = ~self.excluded(bx_, by_) & np.isfinite(bvals)
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(bvals[bok].max()) if bok.any() else (float(finite.max()) if finite.size else 1.0)
        if hi - lo < 1.0:
            hi = lo + 1.0
        norm = np.clip((np.nan_to_num(crop, nan=lo) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        img = cv2.resize(cv2.applyColorMap(norm, self.colormap), (cw * s, ch * s), interpolation=cv2.INTER_NEAREST)

        cx, cy = self.center_position
        dark = img.copy()
        for yy in range(max(y0, zy0), min(y1, zy1)):
            for xx in range(max(x0, zx0), min(x1, zx1)):
                if self.excluded(xx, yy):
                    px, py = (xx - zx0) * s, (yy - zy0) * s
                    dark[py:py + s, px:px + s] = (dark[py:py + s, px:px + s] * 0.35).astype(np.uint8)
                    if s >= 6:
                        cv2.line(dark, (px, py + s - 1), (px + s - 1, py), (90, 90, 90), 1)
        img = dark
        if s >= 8:
            for k in range(1, cw):
                cv2.line(img, (k * s, 0), (k * s, ch * s - 1), (25, 25, 25), 1)
            for k in range(1, ch):
                cv2.line(img, (0, k * s), (cw * s - 1, k * s), (25, 25, 25), 1)

        def c(xx, yy):
            return int((xx - zx0 + 0.5) * s), int((yy - zy0 + 0.5) * s)

        cv2.rectangle(img, ((x0 - zx0) * s, (y0 - zy0) * s), ((x1 - zx0) * s - 1, (y1 - zy0) * s - 1), (255, 255, 0), 2)
        if self.box_min_dist > 0 and zx0 <= cx < zx1 and zy0 <= cy < zy1:
            cv2.drawMarker(img, c(cx, cy), (0, 0, 255), cv2.MARKER_TRIANGLE_DOWN, max(8, s), 2)
        if self.box_hot is not None and zx0 <= self.box_hot[0] < zx1 and zy0 <= self.box_hot[1] < zy1:
            hx, hy = self.box_hot
            px, py = c(hx, hy)
            for xx in range(0, cw * s, 10):
                cv2.line(img, (xx, py), (min(xx + 5, cw * s - 1), py), (255, 255, 0), 1)
            for yy in range(0, ch * s, 10):
                cv2.line(img, (px, yy), (px, min(yy + 5, ch * s - 1)), (255, 255, 0), 1)
            cv2.rectangle(img, ((hx - zx0) * s, (hy - zy0) * s), ((hx - zx0 + 1) * s - 1, (hy - zy0 + 1) * s - 1),
                          (0, 0, 0), 3)
            cv2.rectangle(img, ((hx - zx0) * s, (hy - zy0) * s), ((hx - zx0 + 1) * s - 1, (hy - zy0 + 1) * s - 1),
                          (255, 255, 0), 2)
            cv2.drawMarker(img, (px, py), (0, 0, 0), cv2.MARKER_CROSS, max(14, 2 * s), 4)
            cv2.drawMarker(img, (px, py), (255, 255, 0), cv2.MARKER_CROSS, max(14, 2 * s), 2)
        if s >= 26:
            fs = 0.3 if s < 34 else 0.4
            for yy in range(ch):
                for xx in range(cw):
                    t = crop[yy, xx]
                    if np.isfinite(t):
                        lum = norm[yy, xx]
                        col = (0, 0, 0) if lum > 150 else (255, 255, 255)
                        cv2.putText(img, f"{t:.0f}", (xx * s + 2, yy * s + s // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1)

        ox = (width - cw * s) // 2
        panel[title_h:title_h + ch * s, ox:ox + cw * s] = img

        by = title_h + ch * s + 10
        bw = min(cw * s, width - 2 * pad)
        bx = (width - bw) // 2
        grad = np.tile(np.linspace(0, 255, bw).astype(np.uint8), (12, 1))
        panel[by:by + 12, bx:bx + bw] = cv2.applyColorMap(grad, self.colormap)
        cv2.putText(panel, f"{lo:.0f} C", (bx, by + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        cv2.putText(panel, f">={hi:.0f} C", (bx + bw - 70, by + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        legend = "blaatt kryss = varmeste maalte piksel i boksen   skravert = ikke med (naer dysen)"
        if self.box_hot is not None and np.isfinite(self.cross_temp):
            cv2.putText(panel, f"Kryss {self.cross_temp:.1f} C  ({self.box_hot[0]}, {self.box_hot[1]})",
                        (width - 285, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(panel, legend, (bx, by + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        return panel

    # Live plot of the control temperature
    def draw_temperature_plot(self, samples, width=560, height=420):
        plot = np.zeros((height, width, 3), dtype=np.uint8)
        x0, y0, x1, y1 = 70, height - 60, width - 24, 70
        cv2.rectangle(plot, (0, 0), (width - 1, height - 1), (35, 35, 35), 1)
        cv2.putText(plot, "Kryss-temperatur over tid", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        cv2.putText(plot, f"Tid [s] (siste {self.plot_seconds} s)", (x0 + 140, height - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.putText(plot, "Temp [C]", (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        if not self.history:
            return plot
        now = self.history[-1][0]
        data = [h for h in self.history if now - h[0] <= self.plot_seconds]
        arr = np.array([h[1:] for h in data], dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return plot
        lo, hi = float(np.min(finite)), float(np.max(finite))
        lo, hi = 10 * np.floor((lo - 5) / 10), 10 * np.ceil((hi + 5) / 10)
        lo, hi = max(lo, PLOT_MIN_TEMP), min(hi, PLOT_MAX_TEMP)
        if hi - lo < 20:
            hi = lo + 20

        def ty(t):
            return int(y0 - (t - lo) / (hi - lo) * (y0 - y1))

        def tx(t):
            return int(x1 - (now - t) / self.plot_seconds * (x1 - x0))

        step = 10 if hi - lo <= 80 else 20
        for temp in np.arange(lo, hi + 0.1, step):
            y = ty(temp)
            cv2.line(plot, (x0, y), (x1, y), (45, 45, 45), 1)
            cv2.putText(plot, f"{temp:.0f}", (24, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        for sec in range(0, self.plot_seconds + 1, 10):
            x = tx(now - sec)
            cv2.line(plot, (x, y0), (x, y1), (45, 45, 45), 1)
            cv2.putText(plot, f"{-sec}", (x - 12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        cv2.line(plot, (x0, y0), (x1, y0), (180, 180, 180), 1)
        cv2.line(plot, (x0, y0), (x0, y1), (180, 180, 180), 1)

        ts = [h[0] for h in data]
        series = [(3, (200, 200, 200), 1, "settpunkt"), (1, (0, 165, 255), 1, "logg-grense"),
                  (0, (255, 255, 0), 2, "kryss")]
        for k, (col, color, thick, name) in enumerate(series):
            prev = None
            for t, v in zip(ts, arr[:, col]):
                if not np.isfinite(v):
                    prev = None
                    continue
                p = (tx(t), ty(float(np.clip(v, lo, hi))))
                if prev is not None:
                    cv2.line(plot, prev, p, color, thick)
                prev = p
            cv2.putText(plot, name, (x0 + 60 + k * 110, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1 + (thick > 1))
        last = arr[-1, 0]
        if np.isfinite(last):
            cv2.putText(plot, f"{last:.1f} C", (x1 - 90, max(y1 + 16, ty(float(np.clip(last, lo, hi))) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        return plot

    # Puts camera image, zoom and plot together
    def compose_canvas(self, full_view, zoom_view, plot_view):
        padding = 20
        label_space = 36
        info_height = 170

        content_height = max(full_view.shape[0], zoom_view.shape[0], plot_view.shape[0])
        canvas_height = content_height + label_space + padding * 2 + info_height
        canvas_width = full_view.shape[1] + zoom_view.shape[1] + plot_view.shape[1] + padding * 4
        canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

        full_x = padding
        zoom_x = full_x + full_view.shape[1] + padding
        plot_x = zoom_x + zoom_view.shape[1] + padding
        frame_y = padding + label_space

        canvas[frame_y : frame_y + full_view.shape[0], full_x : full_x + full_view.shape[1]] = full_view
        canvas[frame_y : frame_y + zoom_view.shape[0], zoom_x : zoom_x + zoom_view.shape[1]] = zoom_view
        canvas[frame_y : frame_y + plot_view.shape[0], plot_x : plot_x + plot_view.shape[1]] = plot_view

        cv2.putText(canvas, "Full frame", (full_x, padding + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(canvas, "Zoomed rectangle", (zoom_x, padding + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(canvas, "Live plot", (plot_x, padding + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        self.layout = {
            "full_x": full_x,
            "frame_y": frame_y,
            "full_width": full_view.shape[1],
            "full_height": full_view.shape[0],
        }
        return canvas

    # ------------------------------------------------------------
    # Live processing loop
    # ------------------------------------------------------------
    # Opens the camera and starts the loop
    def _run(self):
        cap = cv2.VideoCapture(self.device, self.backend)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("Y", "U", "Y", "2"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 256)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 384)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        if self.backend == cv2.CAP_DSHOW:
            cap.set(cv2.CAP_PROP_FORMAT, -1)

        if not cap.isOpened():
            raise RuntimeError("Unable to open camera TC001")

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        try:
            cv2.setMouseCallback(self.window_name, self._on_mouse)
        except cv2.error as exc:
            print(f"Museklikk ikke tilgjengelig ({exc}); bruk --layer-line X Y for aa plassere maalelinjen.")
        if self.box_offset is not None:
            cv2.createTrackbar("Boks X", self.window_name, int(self.box_pos[0]), 191, lambda v: None)
            cv2.createTrackbar("Boks Y", self.window_name, int(self.box_pos[1]), 255, lambda v: None)
            cv2.createTrackbar("Boks bredde", self.window_name, int(min(self.box_half_w, BOX_W_MAX)), BOX_W_MAX, lambda v: None)
            cv2.createTrackbar("Boks hoyde", self.window_name, int(self.box_half_h), 8, lambda v: None)
            cv2.createTrackbar("Min avstand", self.window_name, int(self.box_min_dist), 10, lambda v: None)
            cv2.createTrackbar("Logg min C", self.window_name, int(self.log_min_temp), 250, lambda v: None)
        if self.pdt is not None:
            cv2.createTrackbar("PDT R", self.window_name, int(self.pdt.radius), 15, lambda v: None)
            cv2.createTrackbar("PDT Y", self.window_name, int(self.pdt.y_offset) + 20, 40, lambda v: None)
            cv2.createTrackbar("PDT BlueLim", self.window_name, int(self.pdt.blue_lim), 180, lambda v: None)
            cv2.createTrackbar("PDT MaxDist", self.window_name, int(self.pdt.max_move or 0), 50, lambda v: None)
        try:
            self._loop(cap)
        finally:
            cap.release()
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            cv2.destroyAllWindows()

    # Reads frames, measures, controls the fan and logs
    def _loop(self, cap):
        global CALIB_OFFSET

        print(f"Dysespiss (referanse for boksen): {self.center_position}")

        bad_frames = 0
        window_sized = False
        while not self.stop_flag:
            # --- Read frame ---
            ret, frame = cap.read()
            buf = frame.ravel() if ret and frame is not None else None
            if buf is None or buf.size != 384 * 256 * 2:
                bad_frames += 1
                if bad_frames % 50 == 1:
                    shape = None if frame is None else frame.shape
                    print(f"Ugyldig/ingen bilde fra kamera (ret={ret}, shape={shape}). "
                          f"Feil kamera-indeks, feil backend, eller kameraet er i bruk av en annen app?")
                if cv2.waitKey(10) in (ord("q"), 27):
                    self.stop_flag = True
                continue
            bad_frames = 0

            reshaped = buf.reshape(384, 256, 2)
            visual_half, thermal_half = np.array_split(reshaped, 2)

            # --- Convert raw frame -> temperatures ---
            raw_temps = self.decode_temperatures(thermal_half)
            raw_temps = np.rot90(raw_temps, 3)
            temps = emissivity_correct(raw_temps, self.emissivity)

            if self._pending_click is not None:
                self.set_measure_position(*self._pending_click)
                self._pending_click = None

            # --- Follow the nozzle ---
            if self.auto_center:
                if self._auto_center_pending:
                    if self.nozzle.start(temps, self.center_position, self.pixel_points):
                        self._auto_center_pending = False
                tracked = self.nozzle.update(temps)
                if tracked is not None:
                    self.center_position, self.pixel_points = tracked

            height_t, width_t = temps.shape[:2]
            cx, cy = self.center_position
            cx = int(np.clip(cx, 0, width_t - 1))
            cy = int(np.clip(cy, 0, height_t - 1))
            self.center_position = (cx, cy)

            # --- Measuring points and box ---
            samples = self.sample_custom_pixels(temps)
            self.filter_samples(samples)
            self.layer_left, self.layer_right = self.layer_sides(samples)
            if self.box_offset is not None:
                self.box_half_w = cv2.getTrackbarPos("Boks bredde", self.window_name)
                self.box_half_h = cv2.getTrackbarPos("Boks hoyde", self.window_name)
                self.box_pos = (cv2.getTrackbarPos("Boks X", self.window_name),
                                cv2.getTrackbarPos("Boks Y", self.window_name))
                self.box_min_dist = cv2.getTrackbarPos("Min avstand", self.window_name)
                self.log_min_temp = cv2.getTrackbarPos("Logg min C", self.window_name)
                self.box_temp, self.box_hot = self.measure_box(temps)
            center_temp = float(emissivity_correct(raw_temps[cy, cx], self.center_point_emissivity))
            self.latest_center_temp = center_temp

            # --- PDT tracking ---
            if self.pdt is not None:
                self.pdt.radius = max(1, cv2.getTrackbarPos("PDT R", self.window_name))
                self.pdt.y_offset = cv2.getTrackbarPos("PDT Y", self.window_name) - 20
                self.pdt.blue_lim = cv2.getTrackbarPos("PDT BlueLim", self.window_name)
                max_dist = cv2.getTrackbarPos("PDT MaxDist", self.window_name)
                self.pdt.max_move = float(max_dist) if max_dist > 0 else None
                hot = None
                if self.auto_center and self.nozzle.state == "OK" and self.nozzle.hot_est is not None:
                    hot = self.nozzle.hot_est
                self.pdt_result = self.pdt.update(temps, hot=hot)
                if self.pdt_result["valid"] and np.isfinite(self.pdt_result["temp"]):
                    self.pdt_last_valid = self.pdt_result["temp"]
                    self.pdt_last_valid_time = time.time()

            # --- Control temperature (with HOLD) and fan ---
            control_temp = self.compute_control_temp(samples, center_temp)
            self.latest_control_temp = control_temp
            now_s = time.time()
            if np.isfinite(control_temp):
                self.ctrl_last_valid_time = now_s
                self.ctrl_state = "OK"
            elif now_s - self.ctrl_last_valid_time <= self.ctrl_hold_time:
                self.ctrl_state = "HOLD"
            else:
                self.ctrl_state = "NO DATA"

            if self.fan is not None:
                self.fan.read_messages()
                if not self.fan.auto:
                    self.fan.update(np.nan)
                    self.fan.send()
                elif self.ctrl_state == "OK":
                    self.fan.update(control_temp)
                    self.fan.send()
                    self._warned_no_temp = False
                elif self.ctrl_state == "HOLD":
                    self.fan.last_update = now_s
                    self.fan.send()
                elif not self._warned_no_temp:
                    print("Ingen gyldig styretemperatur, sender ikke til vifte.")
                    self._warned_no_temp = True

            # --- CSV recording ---
            if self.recording:
                now = round(time.time() * 1000)
                if now - self.last_csv_time >= self.csv_interval_ms:
                    ts = round(time.time() * 1000)
                    self.log_paused = self.log_min_temp > 0 and not (
                        np.isfinite(self.cross_temp) and self.cross_temp >= self.log_min_temp)
                    if self.log_paused:
                        self.log_skipped += 1
                        self.last_csv_time = now
                    else:
                        if self.fan is not None:
                            fan_cols = [
                                f"{self.fan.setpoint:.1f}",
                                str(self.fan.pwm),
                                "auto" if self.fan.auto else "manual",
                            ]
                        else:
                            fan_cols = ["", "", ""]
                        ctrl_str = f"{control_temp:.3f}" if np.isfinite(control_temp) else ""
                        f3 = lambda t: f"{t:.3f}" if np.isfinite(t) else ""
                        bmx, bmy = self.box_center() if self.box_offset is not None else ("", "")
                        formatted_row = [ts, f3(self.cross_temp),
                                         "" if self.box_hot is None else self.box_hot[0],
                                         "" if self.box_hot is None else self.box_hot[1],
                                         ctrl_str] + fan_cols + [
                            self.ctrl_state,
                            bmx, bmy,
                            2 * self.box_half_w + 1,
                            2 * self.box_half_h + 1,
                            self.box_min_dist,
                        ]
                        self._append_csv_row(formatted_row)
                        self.last_csv_time = now
                    if False:
                        pr = self.pdt_result
                        if pr is not None:
                            pdt_cols = [
                                f"{pr['temp']:.3f}" if np.isfinite(pr["temp"]) else "",
                                int(pr["valid"]),
                                pr["reason"],
                                "" if pr["x"] is None else pr["x"],
                                "" if pr["y"] is None else pr["y"],
                                f"{pr['hot_temp']:.3f}",
                                pr["hot_x"],
                                pr["hot_y"],
                                self.pdt.radius,
                            ]
                        else:
                            pdt_cols = [""] * 9
                        filter_cols = [
                            self.ctrl_points_used,
                            self.ctrl_state,
                            self.center_position[0],
                            self.center_position[1],
                            self.nozzle.state if self.auto_center else "OFF",
                            f"{self.layer_left:.3f}" if np.isfinite(self.layer_left) else "",
                            f"{self.layer_right:.3f}" if np.isfinite(self.layer_right) else "",
                            f"{self.box_temp:.3f}" if np.isfinite(self.box_temp) else "",
                            "" if self.box_hot is None else self.box_hot[0],
                            "" if self.box_hot is None else self.box_hot[1],
                            f"{self.box_left:.3f}" if np.isfinite(self.box_left) else "",
                            f"{self.box_right:.3f}" if np.isfinite(self.box_right) else "",
                            f"{self.box_cold:.3f}" if np.isfinite(self.box_cold) else "",
                        ]
                        pass

                if self.raw_every > 0 and self._raw_frame_counter % self.raw_every == 0:
                    self._save_raw_frame(raw_temps, round(time.time() * 1000))
                self._raw_frame_counter += 1

            # --- Display ---
            visual_bgr = cv2.cvtColor(visual_half, cv2.COLOR_YUV2BGR_YUYV)
            visual_gray = cv2.cvtColor(visual_bgr, cv2.COLOR_BGR2GRAY)
            full_frame = cv2.applyColorMap(visual_gray, self.colormap)
            full_frame = cv2.rotate(full_frame, cv2.ROTATE_90_CLOCKWISE)

            disp = cv2.resize(
                visual_bgr,
                (visual_bgr.shape[1] * self.scale, visual_bgr.shape[0] * self.scale),
            )

            disp_color = cv2.applyColorMap(disp, self.colormap)
            disp_color = cv2.rotate(disp_color, cv2.ROTATE_90_CLOCKWISE)

            height, width = disp_color.shape[:2]
            self.scale_x = width / temps.shape[1]
            self.scale_y = height / temps.shape[0]

            if self.box_offset is not None and self.box_rect is not None:
                bx0, by0, bx1, by1 = self.box_rect
                cv2.rectangle(disp_color, (int(bx0 * self.scale_x), int(by0 * self.scale_y)),
                              (int(bx1 * self.scale_x) - 1, int(by1 * self.scale_y) - 1), (255, 255, 0), 2)
                if self.box_hot is not None:
                    hx, hy = self.box_hot
                    cv2.drawMarker(disp_color, (int((hx + 0.5) * self.scale_x), int((hy + 0.5) * self.scale_y)),
                                   (255, 255, 0), cv2.MARKER_CROSS, 10, 2)

            self._draw_overlay_panel(disp_color, (12, 12), (410, 140), alpha=0.58)
            self._draw_overlay_panel(disp_color, (12, height - 40), (width - 12, height - 10), alpha=0.52)
            self._draw_overlay_panel(disp_color, (width - 150, 12), (width - 12, 54), alpha=0.5)

            fmt_t = lambda t: f"{t:.1f}" if np.isfinite(t) else "--"
            cv2.putText(disp_color, f"Kryss        {fmt_t(self.cross_temp)} C", (24, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 0), 2)
            kpos = "--" if self.box_hot is None else f"({self.box_hot[0]}, {self.box_hot[1]})"
            bpos = "--" if self.box_pos is None else f"({self.box_pos[0]}, {self.box_pos[1]})"
            cv2.putText(disp_color, f"Kryss {kpos}   boks {bpos} {2 * self.box_half_w + 1}x{2 * self.box_half_h + 1}",
                        (24, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            ctrl_txt = f"{control_temp:.1f} C" if np.isfinite(control_temp) else "--"
            ctrl_color = {"OK": (220, 220, 220), "HOLD": (0, 200, 255), "NO DATA": (0, 0, 255)}[self.ctrl_state]
            state_txt = "" if self.ctrl_state == "OK" else f" {self.ctrl_state}"
            cv2.putText(disp_color, f"Ctrl Temp    {ctrl_txt} ({self.control_source}){state_txt}", (24, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, ctrl_color, 1)
            if self.fan is not None:
                mode = "AUTO" if self.fan.auto else "MAN"
                fan_txt = f"Fan {mode}  SP {self.fan.setpoint:.0f} C  PWM {self.fan.pwm}"
            else:
                fan_txt = "Fan          not connected"
            cv2.putText(disp_color, fan_txt, (24, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 120), 1)
            if not self.recording:
                csv_status, csv_color = "IDLE", (220, 220, 220)
            elif self.log_paused:
                csv_status, csv_color = f"PAUSE (< {self.log_min_temp} C)  {len(self.csv_rows)} rader", (0, 165, 255)
            else:
                csv_status, csv_color = f"REC ({len(self.csv_rows)} rader, {self.log_skipped} hoppet over)", (220, 220, 220)
            cv2.putText(disp_color, f"CSV          {csv_status}", (24, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.52, csv_color, 1)
            cv2.putText(
                disp_color,
                "Klikk = flytt boks  R csv  C cal  V/S video  Z nullstill boks  A auto/man  Q",
                (24, height - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (220, 220, 220),
                1,
            )

            indicator_color = (0, 0, 255) if self.record_video else (70, 70, 120)
            cv2.circle(disp_color, (width - 116, 33), 7, indicator_color, -1)
            status_label = "REC" if self.record_video else "IDLE"
            status_color = (245, 245, 245) if self.record_video else (210, 210, 210)
            cv2.putText(disp_color, status_label, (width - 102, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2)
            cv2.putText(
                disp_color,
                self._format_recording_time(),
                (width - 102, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (220, 220, 220),
                1,
            )

            self.history.append((time.time(), self.cross_temp,
                                 float(self.log_min_temp) if self.log_min_temp > 0 else np.nan, np.nan,
                                 self.fan.setpoint if self.fan is not None else np.nan))
            # --- Zoom and live plot ---
            panel_w = max(680, int(width * 0.75))
            zoom_view = self.draw_box_zoom(temps, panel_w, max_height=max(200, height - 260))
            plot_view = self.draw_temperature_plot(samples, width=panel_w, height=height - zoom_view.shape[0])
            plot_view = np.vstack([zoom_view, plot_view])
            if plot_view.shape[0] != disp_color.shape[0]:
                plot_view = cv2.resize(plot_view, (plot_view.shape[1], disp_color.shape[0]), interpolation=cv2.INTER_AREA)
            combined = np.hstack([disp_color, plot_view])

            if not window_sized:
                cv2.resizeWindow(self.window_name, combined.shape[1], combined.shape[0])
                window_sized = True
            cv2.imshow(self.window_name, combined)

            # --- Keyboard ---
            key = cv2.waitKeyEx(1)
            if key == ord("c"):
                print(f"Krysset maales naa til {self.cross_temp:.1f} C. Skriv inn referansetemperaturen:")
                try:
                    ref_temp = float(input().replace(",", "."))
                    if not np.isfinite(self.cross_temp):
                        raise ValueError
                    k = self.emissivity ** 0.25
                    CALIB_OFFSET += ((ref_temp + 273.15) * k) - ((self.cross_temp + 273.15) * k)
                    print(f"Calibration applied: offset = {CALIB_OFFSET:.2f}")
                except ValueError:
                    print("Invalid number, calibration skipped.")
            elif key == ord("z"):
                self.reset_positions()
            elif key == ord("r"):
                self.toggle_recording()
            elif key == ord("a") and self.fan is not None:
                self.fan.toggle_mode()
            elif key == KEY_UP and self.fan is not None:
                self.fan.adjust(+1)
            elif key == KEY_DOWN and self.fan is not None:
                self.fan.adjust(-1)
            elif key == KEY_RIGHT and self.fan is not None:
                self.fan.adjust(+1, fine=True)
            elif key == KEY_LEFT and self.fan is not None:
                self.fan.adjust(-1, fine=True)
            elif key == ord("v") and not self.record_video:
                self.start_video()
            elif key == ord("s") and self.record_video:
                self.stop_video()
            elif key == ord("q") or key == 27:
                print("Quit requested.")
                self.stop_flag = True

            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                self.stop_flag = True

            if self.record_video:
                frame_size = (combined.shape[1], combined.shape[0])
                if self._ensure_video_writer(frame_size):
                    self.video_writer.write(combined)


# ------------------------------------------------------------
# Command line and start-up
# ------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Frittstaaende IR-kamera logger (TC001)")
    parser.add_argument("--device", type=int, default=2, help="Kameraindeks (standard: 2)")
    parser.add_argument(
        "--preset",
        choices=["side", "front", "fast"],
        default=None,
        help="Ferdige innstillinger. side: kamera paa printhodet, sett fra siden (maalepunkter P0-P12). "
             "front: kamera paa printhodet, sett forfra (maalelinje langs laget, klikk for aa flytte). "
             "fast: kamera fast paa rammen, PDT som i artikkelen. Valg du skriver selv overstyrer presetet",
    )
    parser.add_argument("--layer-line", type=int, nargs=2, metavar=("X", "Y"), default=None,
                        help="Maalelinje langs laget sentrert paa (X, Y) i stedet for P0-P12. "
                             "Kan flyttes med museklikk mens programmet kjoerer")
    parser.add_argument("--line-half-width", type=int, default=14,
                        help="Maalelinjen gaar saa mange px til hver side av dysen (standard: 14)")
    parser.add_argument("--line-gap", type=int, default=3,
                        help="Hopp over saa mange px rett under dysen (standard: 3)")
    parser.add_argument("--tag", default=None,
                        help="Navn paa kameraet i filnavn og vindustittel (standard: presetets navn)")
    parser.add_argument("--list-cameras", action="store_true",
                        help="Finn alle TC001-kameraer, vis et bilde fra hvert med indeksen, og avslutt")
    parser.add_argument(
        "--folder",
        default=None,
        help="Mappe for CSV/video (standard: ./ir_sessions/session_<dato_tid>)",
    )
    parser.add_argument(
        "--backend",
        choices=["dshow", "msmf", "any"],
        default="msmf",
        help="Kamera-backend i OpenCV (standard: msmf)",
    )
    parser.add_argument("--port", default="COM4", help="Seriellport til Arduino (standard: COM4)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--setpoint", type=float, default=170, help="Settpunkt i C (standard: 170, PA6-CF)")
    parser.add_argument("--box", type=int, nargs=2, metavar=("X", "Y"), default=None,
                        help=f"Midt i boksen (standard: rett under senteret/dysespissen, {BOX_BELOW} rader ned). "
                             "Boksen boer staa midt under dysen, ellers blir venstre/hoeyre-sammenligningen skjev")
    parser.add_argument("--no-box", action="store_true", help="Ingen boks (styr paa maalepunktene i stedet)")
    parser.add_argument("--box-half-w", type=int, default=BOX_HALF_W,
                        help=f"Boksens halve bredde, px (standard: {BOX_HALF_W} -> {2 * BOX_HALF_W + 1} px bred)")
    parser.add_argument("--box-half-h", type=int, default=BOX_HALF_H,
                        help=f"Boksens halve hoeyde, px (standard: {BOX_HALF_H} -> {2 * BOX_HALF_H + 1} px hoey)")
    parser.add_argument("--box-min-dist", type=int, default=BOX_MIN_DIST,
                        help=f"Piksler naermere senteret (dysespissen) enn dette er ikke med (standard: {BOX_MIN_DIST})")
    parser.add_argument("--log-min-temp", type=float, default=LOG_MIN_TEMP,
                        help=f"Logg ikke rader der krysset er kaldere enn dette, C; 0 = logg alt (standard: {LOG_MIN_TEMP})")
    parser.add_argument("--box-top", type=int, default=BOX_TOP,
                        help=f"Snitt av de N varmeste pikslene i boksen; 1 = ren maks (standard: {BOX_TOP})")
    parser.add_argument("--center", type=int, nargs=2, metavar=("X", "Y"), default=None,
                        help=f"Senter = dysespissen (standard: {INITIAL_CENTER_POINT[0]} {INITIAL_CENTER_POINT[1]})")
    parser.add_argument("--arc-radius", type=float, default=None,
                        help="Tegn buen P0-P12 i denne avstanden (px) under senteret i stedet for PIXEL_POINTS")
    parser.add_argument("--kp", type=float, default=5.0, help="P-forsterkning [PWM per C] (standard: 5)")
    parser.add_argument("--ki", type=float, default=0.5, help="I-forsterkning [PWM per C*s] (standard: 0.5)")
    parser.add_argument("--fan-min", type=int, default=0, help="Laveste PWM viften klarer aa gaa paa (standard: 0)")
    parser.add_argument(
        "--control-source",
        choices=["kryss", "boxcold", "box", "mean", "max", "center", "pdt"],
        default="kryss",
        help="Hvilken temperatur det reguleres paa (standard: snitt av maalepunktene; pdt aktiverer --pdt)",
    )
    parser.add_argument("--auto-center", action="store_true",
                        help="Start med automatisk sentrering paa dysen (kan ogsaa slaas av/paa med T)")
    parser.add_argument("--track-radius", type=int, default=4,
                        help="Soekeomraade, px til hver side og nedover (standard: 4)")
    parser.add_argument("--track-min-temp", type=float, default=100.0,
                        help="Funnet bare hvis maks i soekeomraadet er over dette, C (standard: 100)")
    parser.add_argument("--track-delta", type=float, default=5.0,
                        help="Piksler innen saa mange C fra maks brukes i tyngdepunktet (standard: 5)")
    parser.add_argument("--track-alpha", type=float, default=0.7,
                        help="Glatting 0-1: lav = rolig, hoey = raskt (standard: 0.7)")
    parser.add_argument("--track-max-step", type=float, default=4.0, help="Maks flytting per bilde, px (standard: 4)")
    parser.add_argument("--track-up", type=int, default=0,
                        help="Antall rader OVER startpunktet som er med i soeket (standard: 0 = bare laget og "
                             "nedover, saa dysespissen og varmeblokken aldri er med)")
    parser.add_argument("--track-axes", choices=["xy", "y"], default="y",
                        help="y: maalepunktene flyttes bare opp/ned (standard). xy: ogsaa sidelengs")
    parser.add_argument("--track-free", dest="track_fixed", action="store_false",
                        help="Gammel sporing: soek rundt forrige posisjon og foelg dysen rundt i bildet "
                             "(bare for fast kamera paa rammen)")
    parser.set_defaults(track_fixed=True)
    parser.add_argument("--point-min-temp", type=float, default=POINT_MIN_TEMP,
                        help="Maalepunkt under denne temp. droppes fra styringen (kan justeres live, 0 = av)")
    parser.add_argument("--point-max-temp", type=float, default=POINT_MAX_TEMP,
                        help="Maalepunkt over denne temp. droppes fra styringen (f.eks. punktet ser dysen)")
    parser.add_argument("--point-max-dev", type=float, default=POINT_MAX_DEV,
                        help="Maalepunkt som avviker mer enn dette (C) fra medianen droppes (kan justeres live, 0 = av)")
    parser.add_argument("--point-drop-mode", choices=["any", "edges"], default=POINT_DROP_MODE,
                        help="any: alle ugyldige punkter droppes. edges: bare ytterste punkter fra hver ende")
    parser.add_argument("--min-valid-points", type=int, default=MIN_VALID_POINTS,
                        help="Minst saa mange gyldige punkter for aa styre (standard: 3)")
    parser.add_argument("--ctrl-hold", type=float, default=CTRL_HOLD_TIME,
                        help="Sek. siste PWM holdes naar data er ugyldige, foer det sluttes aa sende (standard: 2)")
    parser.add_argument("--pdt", action="store_true", help="Aktiver PDT-sporing (varmeste punkt = dyse)")
    parser.add_argument("--pdt-radius", type=int, default=3, help="Sirkelradius i piksler (standard: 3)")
    parser.add_argument("--pdt-yoff", type=int, default=0, help="Vertikal offset fra varmeste piksel (standard: 0)")
    parser.add_argument("--pdt-bluelim", type=int, default=30, help="Halv bredde av ekskludert sektor, grader (standard: 30)")
    parser.add_argument(
        "--pdt-block-angle",
        type=float,
        default=270.0,
        help="Retning til printerhodet i bildet, grader: 0=hoeyre, 90=ned, 180=venstre, 270=opp (standard: 270)",
    )
    parser.add_argument("--pdt-min-move", type=float, default=1.0, help="Min. bevegelse px/bilde for ny retning (standard: 1)")
    parser.add_argument("--pdt-max-move", type=float, default=None, help="Maks px/bilde; over dette = tomgang, ugyldig")
    parser.add_argument("--pdt-avg", type=int, default=0, help="Snitt over (2n+1)^2 piksler rundt PDT-punktet (standard: 0)")
    parser.add_argument(
        "--pdt-min-temp",
        type=float,
        default=None,
        help="PDT under denne temperaturen forkastes som 'utenfor delen' (f.eks. sengtemp + 5 C)",
    )
    parser.add_argument("--pdt-dir-frames", type=int, default=3,
                        help="Antall bilder bevegelsesretningen beregnes over (artikkelen: 1). Standard: 3")
    parser.add_argument("--pdt-hold", type=float, default=PDT_HOLD_TIME, help="Sek. siste gyldige PDT holdes for styring")
    parser.add_argument(
        "--csv-format",
        choices=["no", "en"],
        default="no",
        help="no: semikolon + desimalkomma (norsk Excel, standard). en: komma + punktum (Python/pandas)",
    )
    parser.add_argument("--no-xlsx", action="store_true", help="Ikke lag .xlsx med graf")
    parser.add_argument("--no-csv-with-video", action="store_true", help="V starter bare video, ikke CSV")
    parser.add_argument("--save-raw", type=int, default=0, metavar="N",
                        help="Under opptak: lagre hvert N-te raa temperaturbilde (16-bit PNG) med automatisk "
                             "dyseposisjon i raw_<tid>/labels_auto.csv, som treningsdata for ML. 0 = av (standard). "
                             "N=5 gir 5 bilder/s, ca. 30-60 MB per minutt")
    parser.add_argument("--record", action="store_true", help="Start CSV-logging med en gang")
    parser.add_argument("--video", action="store_true", help="Start videoopptak med en gang")
    args = parser.parse_args()
    apply_preset(parser, args)
    return args


PRESETS = {
    "side": {
        "auto_center": False,
        "pdt": False,
    },
    "front": {
        "auto_center": True,
        "track_fixed": True,
        "track_radius": 4,
        "track_up": 0,
        "track_axes": "y",
        "track_min_temp": 100.0,
        "pdt": False,
        "layer_line": [93, 106],
    },
    "fast": {
        "pdt": True,
        "auto_center": True,
        "port": "",
        "track_fixed": False,
        "track_up": None,
        "track_axes": "xy",
        "track_min_temp": 150.0,
        "track_radius": 25,
        "track_alpha": 1.0,
        "track_max_step": 20.0,
        "pdt_dir_frames": 3,
    },
}


def _explicit_dests(parser, argv):
    given = set()
    for action in parser._actions:
        for opt in action.option_strings:
            if any(a == opt or a.startswith(opt + "=") for a in argv):
                given.add(action.dest)
    return given


def apply_preset(parser, args):
    if args.preset:
        given = _explicit_dests(parser, sys.argv[1:])
        for key, value in PRESETS[args.preset].items():
            if key not in given:
                setattr(args, key, value)
    if args.tag is None:
        args.tag = args.preset or ""


# Shows each camera index to find the TC001
def list_cameras(backend, max_index=8):
    found = []
    for index in range(max_index + 1):
        print(f"Sjekker indeks {index} ...", flush=True)
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            print(f"Indeks {index}: ingen kamera")
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("Y", "U", "Y", "2"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 256)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 384)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        if backend == cv2.CAP_DSHOW:
            cap.set(cv2.CAP_PROP_FORMAT, -1)
        frame, got_any = None, False
        for _ in range(4):
            ok, frame = cap.read()
            got_any = got_any or (ok and frame is not None)
            if ok and frame is not None and frame.size == 384 * 256 * 2:
                break
        cap.release()
        if not got_any:
            print(f"Indeks {index}: kamera funnet, men gir ingen bilder - trolig i bruk i et annet program (TopView?)")
            continue
        if frame is None or frame.size != 384 * 256 * 2:
            print(f"Indeks {index}: kamera, men ikke TC001-format (webkamera e.l.)")
            continue
        thermal = frame.ravel().reshape(384, 256, 2)[192:]
        temps = np.rot90((thermal[..., 0].astype(np.int32) + (thermal[..., 1].astype(np.int32) << 8)) / 64.0 - 273.15, 3)
        norm = cv2.normalize(temps, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        img = cv2.resize(cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, f"--device {index}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, f"maks {temps.max():.0f} C", (8, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        found.append(img)
        print(f"Indeks {index}: TC001, maks {temps.max():.1f} C")
    if not found:
        print("Fant ingen TC001. Proev en annen --backend (dshow/msmf), eller sjekk USB-kabelen.")
        return
    sheet = np.hstack(found)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kameraoversikt.png")
    cv2.imwrite(out, sheet)
    print(f"Oversikt lagret: {out}. Trykk en tast i vinduet for aa lukke.")
    cv2.imshow("Kameraoversikt", sheet)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    args = parse_args()
    backends = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
    if args.list_cameras:
        list_cameras(backends[args.backend])
        return

    folder = args.folder
    if folder is None:
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ir_sessions", f"session_{ts_str}")

    print(f"Lagrer data i: {folder}")
    print(f"Kamera: device={args.device}, backend={args.backend}"
          + (f", preset={args.preset}" if args.preset else "") + (f", tag={args.tag}" if args.tag else ""))
    camera = IRCameraLogger(session_folder=folder, device=args.device, backend=backends[args.backend])
    camera.set_tag(args.tag)

    camera.control_source = args.control_source
    camera.nozzle = NozzleTracker(
        search_radius=args.track_radius,
        min_temp=args.track_min_temp,
        delta=args.track_delta,
        alpha=args.track_alpha,
        max_step=args.track_max_step,
        fixed_window=args.track_fixed,
        window_up=args.track_up,
        axes=args.track_axes,
    )
    if args.auto_center:
        print("Auto-senter brukes ikke i denne versjonen (boksen staar fast).")
    if False:
        camera.set_auto_center(True)
    if args.center is not None:
        dx, dy = args.center[0] - camera.center_position[0], args.center[1] - camera.center_position[1]
        camera.center_position = tuple(args.center)
        camera.pixel_points = [(x + dx, y + dy) for x, y in camera.pixel_points]
    if args.arc_radius is not None:
        camera.arc_radius = args.arc_radius
        camera.pixel_points = make_arc(*camera.center_position, args.arc_radius)
        print(f"Bue: {len(camera.pixel_points)} punkter i avstand {args.arc_radius:g} px under senteret {camera.center_position}")
    camera.home_center, camera.home_points = camera.center_position, list(camera.pixel_points)
    if args.no_box:
        print("--no-box brukes ikke i denne versjonen: boksen er det eneste som maales.")
    if True:
        if args.box is None:
            args.box = [camera.center_position[0], camera.center_position[1] + BOX_BELOW]
        camera.box_offset = (0, 0)
        camera.box_pos = camera.home_box_pos = (int(args.box[0]), int(args.box[1]))
        camera.box_half_w, camera.box_half_h = args.box_half_w, args.box_half_h
        camera.box_min_dist, camera.box_top = args.box_min_dist, args.box_top
        camera.log_min_temp = int(round(max(0, args.log_min_temp)))
        if camera.log_min_temp > 0:
            print(f"Logger bare naar krysset er minst {camera.log_min_temp} C (dysen mellom studs logges ikke). "
                  f"Endre live med 'Logg min C' (0 = logg alt).")
        print(f"Boks fast i ({args.box[0]}, {args.box[1]}), {2 * args.box_half_w + 1}x{2 * args.box_half_h + 1} px. "
              f"Ikke med: piksler naermere dysespissen {camera.center_position} enn {args.box_min_dist} px, "
              f"og paa/over dens rad. Flytt boksen med Boks X/Y eller klikk.")
        if args.control_source == "kryss":
            print("Styrer paa det blaa krysset: varmeste maalte piksel i boksen.")
        elif args.control_source == "boxcold":
            print("Styrer paa laget foran dysen: den kaldeste siden av boksen (hoeyeste topp-N paa hver side).")
        elif args.control_source == "box":
            print("OBS: styrer paa boks-maks = nylagt streng, som er varmere enn mellomlagstemperaturen.")
    elif args.control_source in ("box", "boxcold"):
        args.control_source = "mean"
        camera.control_source = "mean"
    if args.layer_line is not None:
        camera.layer_line = {"half_width": args.line_half_width, "gap": args.line_gap}
        x, y = args.layer_line
        camera.center_position = (x, y)
        camera.pixel_points = make_layer_line(x, y, **camera.layer_line)
        camera.home_center, camera.home_points = camera.center_position, list(camera.pixel_points)
        print(f"Maalelinje langs laget: rad y={y}, x {x - args.line_half_width}..{x + args.line_half_width} "
              f"(uten |x-{x}|<={args.line_gap}). Klikk i bildet for aa flytte den.")
    camera.point_min_temp = args.point_min_temp
    camera.point_max_temp = args.point_max_temp
    camera.point_max_dev = args.point_max_dev
    camera.point_drop_mode = args.point_drop_mode
    camera.min_valid_points = args.min_valid_points
    camera.ctrl_hold_time = args.ctrl_hold
    camera.csv_format = args.csv_format
    camera.raw_every = max(0, args.save_raw)
    camera.write_xlsx = not args.no_xlsx
    camera.csv_with_video = not args.no_csv_with_video

    if args.pdt or args.control_source == "pdt":
        camera.pdt = PDTTracker(
            radius=args.pdt_radius,
            y_offset=args.pdt_yoff,
            blue_lim=args.pdt_bluelim,
            block_angle=args.pdt_block_angle,
            min_move=args.pdt_min_move,
            max_move=args.pdt_max_move,
            avg=args.pdt_avg,
            min_temp=args.pdt_min_temp,
            dir_frames=args.pdt_dir_frames,
        )
        camera.pdt_hold_time = args.pdt_hold
        print(f"PDT-sporing aktiv: R={args.pdt_radius}px, BlueLim={args.pdt_bluelim}, blokkert retning={args.pdt_block_angle}")

    if args.port:
        try:
            camera.fan = FanController(
                args.port,
                baud=args.baud,
                setpoint=args.setpoint,
                kp=args.kp,
                ki=args.ki,
                fan_min=args.fan_min,
            )
            print(f"Viftestyring aktiv: SP={args.setpoint} C, Kp={args.kp}, Ki={args.ki}, kilde={args.control_source}")
        except Exception as exc:
            camera.fan = None
            print(f"ADVARSEL: fikk ikke kontakt med Arduino paa {args.port} ({exc}). Kjoerer uten viftestyring.")
    else:
        print("Ingen --port angitt: kjoerer uten viftestyring.")

    if args.record:
        camera.start_recording()
    if args.video:
        camera.start_video()

    camera.run()


if __name__ == "__main__":
    main()
