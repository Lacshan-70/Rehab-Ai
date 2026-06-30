from ai.movement_engine import RehabFeatureExtractor
from ai.recovery_engine import RecoveryIntelligenceEngine
from ai.deviation_engine import DeviationAnalysisEngine

class RehabPredictor:
    def __init__(self):
        self.ai = RehabFeatureExtractor()
        self.rec = RecoveryIntelligenceEngine()
        self.dev = DeviationAnalysisEngine()

    def get_analysis(self, landmarks):
        joints = self.ai.extract_joints(landmarks)
        
        if joints is None:
            return {
                "status": "WAITING_FOR_SETUP",
                "rep_count": 0, "rom": 0.0, "movement_quality": 0.0,
                "recovery_score": 0.0, "recovery_deviation": 0.0,
                "trend": "N/A", "recommendation": "Please stand back and ensure full leg is visible."
            }
            
        feat = self.ai.process_frame(joints[0], joints[1], joints[2])
        ris = self.rec.calculate_ris(feat['rom'], feat['movement_quality'], feat['rep_count'], 5, 3)
        analysis = self.dev.analyze_trajectory(ris, 65.0, 70.0)
        
        return {
            "status": self.ai.state,
            "rep_count": feat['rep_count'],
            "rom": feat['rom'],
            "movement_quality": feat['movement_quality'],
            "recovery_score": ris,
            "recovery_deviation": analysis['deviation'],
            "trend": analysis['trend'],
            "recommendation": analysis['recommendation']
        }