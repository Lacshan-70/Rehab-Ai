import numpy as np
import time
from collections import deque

class KinematicsEngine:
    @staticmethod
    def calculate_angle(a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        ba = a - b
        bc = c - b
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

    @staticmethod
    def calculate_smoothness(velocity_buffer):
        if len(velocity_buffer) < 3: return 1.0
        accel_variance = np.var(np.diff(velocity_buffer))
        return float(np.clip(1.0 / (1.0 + (accel_variance / 100.0)), 0.0, 1.0))

class RehabFeatureExtractor:
    def __init__(self, target_rom=130.0, flexion_threshold=120.0, extension_threshold=160.0):
        self.target_rom = target_rom
        self.flexion_threshold = flexion_threshold
        self.extension_threshold = extension_threshold
        self.state = "EXTENSION"
        self.rep_count = 0
        self.min_angle = 180.0
        self.max_angle = 0.0
        self.last_rom = 0.0
        self.last_time = time.time()
        self.last_angle = None
        self.last_rep_time = time.time()
        self.velocity_buffer = deque(maxlen=10)
        self.smoothness = 1.0

    def extract_joints(self, landmarks):
        indices = [24, 26, 28] # Hip, Knee, Ankle
        
        # DEBUG: Print confidence scores to terminal
        print(f"DEBUG: Hip:{landmarks[24].visibility:.2f} | Knee:{landmarks[26].visibility:.2f} | Ankle:{landmarks[28].visibility:.2f}")
        
        # Relaxed threshold for easier testing
        threshold = 0.3 
        
        for i in indices:
            if landmarks[i].visibility < threshold:
                return None
        return [[landmarks[i].x, landmarks[i].y, landmarks[i].z] for i in indices]

    def _compute_quality_score(self, current_rom):
        if current_rom == 0: return 0.0
        return round((min(current_rom / self.target_rom, 1.0) * 70.0) + (self.smoothness * 30.0), 2)

    def process_frame(self, hip, knee, ankle):
        current_time = time.time()
        dt = current_time - self.last_time
        current_angle = KinematicsEngine.calculate_angle(hip, knee, ankle)
        
        if self.last_angle is not None and dt > 0.01:
            self.velocity_buffer.append((current_angle - self.last_angle) / dt)
        
        self.last_time = current_time
        self.last_angle = current_angle
        self.smoothness = KinematicsEngine.calculate_smoothness(list(self.velocity_buffer))

        if current_angle < self.min_angle: self.min_angle = current_angle
        if current_angle > self.max_angle: self.max_angle = current_angle

        if self.state == "EXTENSION" and current_angle < self.flexion_threshold:
            self.state = "FLEXION"
        elif self.state == "FLEXION" and current_angle > self.extension_threshold:
            self.state = "EXTENSION"
            if (current_time - self.last_rep_time) > 1.5:
                self.rep_count += 1
                self.last_rom = self.max_angle - self.min_angle
                self.last_rep_time = current_time
            self.min_angle, self.max_angle = 180.0, 0.0

        return {
            "angle": float(round(current_angle, 2)),
            "rom": float(round(max((self.max_angle - self.min_angle), self.last_rom), 2)),
            "movement_quality": float(self._compute_quality_score(self.last_rom)),
            "rep_count": int(self.rep_count)
        }