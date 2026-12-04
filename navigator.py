"""Logika navigasi autonomous gate (mencari titik tengah 2 objek & mengarahkan kapal)."""

from __future__ import annotations

from dataclasses import dataclass

import config


@dataclass(frozen=True)
class Detection:
    """Satu objek hasil deteksi bounding box."""

    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True)
class NavCommand:
    """Perintah gerak hasil keputusan navigator."""

    forward_speed: float  # m/s
    yaw_rate: float  # deg/s (+ = belok kanan, - = belok kiri)
    state: str
    gate_center: tuple[float, float] | None = None
    left_post: Detection | None = None
    right_post: Detection | None = None
    error_x: float = 0.0
    note: str = ""


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class GateNavigator:
    """Menghitung perintah kecepatan maju & yaw rate untuk melintasi gate 2 objek."""

    def __init__(
        self,
        left_classes: tuple[str, ...] = config.LEFT_CLASSES,
        right_classes: tuple[str, ...] = config.RIGHT_CLASSES,
        generic_classes: tuple[str, ...] = config.GENERIC_CLASSES,
        pair_any_if_unmatched: bool = config.PAIR_ANY_CLASS_IF_UNMATCHED,
    ) -> None:
        self._left_classes = {c.lower() for c in left_classes}
        self._right_classes = {c.lower() for c in right_classes}
        self._generic_classes = {c.lower() for c in generic_classes}
        self._pair_any_if_unmatched = pair_any_if_unmatched

        self._prev_error_x: float | None = None
        self._last_gate_time: float | None = None
        self._last_valid_cmd: NavCommand | None = None
        self._pass_until: float = 0.0

    def reset(self) -> None:
        """Reset memori kontroler (misal saat resume dari pause)."""
        self._prev_error_x = None
        self._last_gate_time = None
        self._last_valid_cmd = None
        self._pass_until = 0.0

    def _select_gate_posts(
        self, detections: list[Detection]
    ) -> tuple[Detection | None, Detection | None, str]:
        """Pilih pasangan tiang kiri & kanan dari daftar deteksi.

        Mengembalikan (left_post, right_post, kind) dengan kind in {"paired", "left_only",
        "right_only", "single_unknown", "none"}.
        """
        if not detections:
            return None, None, "none"

        left_candidates = [d for d in detections if d.label.lower() in self._left_classes]
        right_candidates = [d for d in detections if d.label.lower() in self._right_classes]

        if left_candidates and right_candidates:
            left_best = max(left_candidates, key=lambda d: (d.area, d.confidence))
            right_best = max(right_candidates, key=lambda d: (d.area, d.confidence))
            if left_best is right_best:
                return left_best, None, "single_unknown"
            # Urutkan secara geometris di frame agar titik tengah tetap valid
            if left_best.cx <= right_best.cx:
                return left_best, right_best, "paired"
            return right_best, left_best, "paired"

        if left_candidates:
            return max(left_candidates, key=lambda d: (d.area, d.confidence)), None, "left_only"

        if right_candidates:
            return None, max(right_candidates, key=lambda d: (d.area, d.confidence)), "right_only"

        generic = [d for d in detections if d.label.lower() in self._generic_classes]
        pool = generic if generic else (detections if self._pair_any_if_unmatched else [])

        if not pool:
            return None, None, "none"
        if len(pool) == 1:
            return pool[0], None, "single_unknown"

        # Ambil 2 objek terbesar/terdekat lalu urutkan kiri-ke-kanan
        top_two = sorted(pool, key=lambda d: (d.area, d.confidence), reverse=True)[:2]
        top_two.sort(key=lambda d: d.cx)
        return top_two[0], top_two[1], "paired"

    def update(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
        now: float,
        dt: float = 0.1,
    ) -> NavCommand:
        """Hitung perintah gerak kapal berdasarkan deteksi pada frame saat ini."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Dimensi frame harus > 0.")

        dt = max(dt, 1e-3)
        frame_cx = frame_width / 2.0

        # Jika sedang dalam fase melintas gate (kapal sudah masuk di antara 2 tiang)
        if now < self._pass_until:
            return NavCommand(
                forward_speed=_clamp(config.PASS_SPEED, 0.0, config.BATAS_KECEPATAN),
                yaw_rate=0.0,
                state="PASSING_GATE",
                note="Melintas lurus melewati gate",
            )

        left_post, right_post, kind = self._select_gate_posts(detections)

        if kind == "paired" and left_post is not None and right_post is not None:
            gate_cx = (left_post.cx + right_post.cx) / 2.0
            gate_cy = (left_post.cy + right_post.cy) / 2.0
            gate_width = right_post.cx - left_post.cx

            error_x = _clamp((gate_cx - frame_cx) / frame_cx, -1.0, 1.0)
            if abs(error_x) < config.DEADZONE_X:
                error_x_ctrl = 0.0
            else:
                error_x_ctrl = error_x

            d_error = 0.0 if self._prev_error_x is None else (error_x - self._prev_error_x) / dt
            self._prev_error_x = error_x

            yaw_rate = config.KP_YAW * error_x_ctrl + config.KD_YAW * d_error
            yaw_rate = _clamp(yaw_rate, -config.BATAS_BELOK, config.BATAS_BELOK)

            # Laju maju lebih cepat saat sejajar tengah, melambat saat belok tajam
            turn_factor = 1.0 - 0.65 * abs(error_x)
            forward = config.MIN_FORWARD_SPEED + (
                config.CRUISE_SPEED - config.MIN_FORWARD_SPEED
            ) * max(0.0, turn_factor)
            forward = _clamp(forward, 0.0, config.BATAS_KECEPATAN)

            # Jika gate sudah sangat lebar di frame dan relatif lurus, picu mode melintas gate
            if (
                gate_width / frame_width >= config.PASS_WIDTH_RATIO
                and abs(error_x) <= 0.25
            ):
                self._pass_until = now + config.PASS_DURATION
                self._last_gate_time = now
                cmd = NavCommand(
                    forward_speed=_clamp(config.PASS_SPEED, 0.0, config.BATAS_KECEPATAN),
                    yaw_rate=0.0,
                    state="PASSING_GATE",
                    gate_center=(gate_cx, gate_cy),
                    left_post=left_post,
                    right_post=right_post,
                    error_x=error_x,
                    note="Gate dekat -> lurus melintas",
                )
                self._last_valid_cmd = cmd
                return cmd

            cmd = NavCommand(
                forward_speed=forward,
                yaw_rate=yaw_rate,
                state="GATE_LOCKED",
                gate_center=(gate_cx, gate_cy),
                left_post=left_post,
                right_post=right_post,
                error_x=error_x,
                note=f"err={error_x:+.2f}",
            )
            self._last_gate_time = now
            self._last_valid_cmd = cmd
            return cmd

        # Hanya 1 tiang/pelampung terdeteksi -> hindari menabrak & cari pasangannya
        if kind == "left_only" and left_post is not None:
            self._prev_error_x = None
            yaw = _clamp(config.SINGLE_POST_YAW_RATE, -config.BATAS_BELOK, config.BATAS_BELOK)
            spd = _clamp(config.SINGLE_POST_SPEED, 0.0, config.BATAS_KECEPATAN)
            cmd = NavCommand(
                forward_speed=spd,
                yaw_rate=yaw,
                state="SINGLE_LEFT",
                left_post=left_post,
                note="Hanya tiang kiri terlihat -> serong kanan",
            )
            self._last_gate_time = now
            self._last_valid_cmd = cmd
            return cmd

        if kind == "right_only" and right_post is not None:
            self._prev_error_x = None
            yaw = _clamp(-config.SINGLE_POST_YAW_RATE, -config.BATAS_BELOK, config.BATAS_BELOK)
            spd = _clamp(config.SINGLE_POST_SPEED, 0.0, config.BATAS_KECEPATAN)
            cmd = NavCommand(
                forward_speed=spd,
                yaw_rate=yaw,
                state="SINGLE_RIGHT",
                right_post=right_post,
                note="Hanya tiang kanan terlihat -> serong kiri",
            )
            self._last_gate_time = now
            self._last_valid_cmd = cmd
            return cmd

        if kind == "single_unknown" and left_post is not None:
            self._prev_error_x = None
            # Jika objek tunggal berada di kiri tengah frame, serong kanan; begitu juga sebaliknya
            on_left_half = left_post.cx < frame_cx
            yaw_dir = 1.0 if on_left_half else -1.0
            yaw = _clamp(yaw_dir * config.SINGLE_POST_YAW_RATE, -config.BATAS_BELOK, config.BATAS_BELOK)
            spd = _clamp(config.SINGLE_POST_SPEED, 0.0, config.BATAS_KECEPATAN)
            cmd = NavCommand(
                forward_speed=spd,
                yaw_rate=yaw,
                state="AVOID_SINGLE",
                left_post=left_post if on_left_half else None,
                right_post=None if on_left_half else left_post,
                note="1 objek terdeteksi -> geser menjauh & cari pasangan",
            )
            self._last_gate_time = now
            self._last_valid_cmd = cmd
            return cmd

        # Tidak ada deteksi: tahan perintah terakhir sebentar untuk meredam flicker
        self._prev_error_x = None
        if (
            self._last_valid_cmd is not None
            and self._last_gate_time is not None
            and (now - self._last_gate_time) <= config.LOST_COAST_SECONDS
        ):
            return NavCommand(
                forward_speed=self._last_valid_cmd.forward_speed,
                yaw_rate=self._last_valid_cmd.yaw_rate,
                state="COASTING",
                note="Toleransi jeda deteksi",
            )

        return NavCommand(
            forward_speed=_clamp(config.SEARCH_FORWARD_SPEED, 0.0, config.BATAS_KECEPATAN),
            yaw_rate=_clamp(config.SEARCH_YAW_RATE, -config.BATAS_BELOK, config.BATAS_BELOK),
            state="SEARCH",
            note="Gate tidak terlihat -> mencari",
        )
