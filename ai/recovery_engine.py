import numpy as np

class RecoveryIntelligenceEngine:
    def calculate_ris(self, max_rom, movement_quality, completed_reps, target_reps, pain_rating):
        mobility = min(max_rom / 130.0, 1.0) * 0.4
        quality = np.clip(movement_quality / 100.0, 0.0, 1.0) * 0.3
        consistency = np.clip(completed_reps / target_reps, 0.0, 1.0) * 0.2
        comfort = ((10 - np.clip(pain_rating, 0, 10)) / 10.0) * 0.1
        return float(round((mobility + quality + consistency + comfort) * 100.0, 1))