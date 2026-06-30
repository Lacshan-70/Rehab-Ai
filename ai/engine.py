import cv2
import mediapipe as mp
import json
from datetime import datetime
from ai.movement_engine import RehabFeatureExtractor
from ai.recovery_engine import RecoveryIntelligenceEngine
from ai.deviation_engine import DeviationAnalysisEngine

class RehabAIEngine:
    def __init__(self, patient_id="P001", exercise="Knee_Flexion"):
        # Internalize dependencies
        self.mp_pose = mp.solutions.pose.Pose()
        self.ai = RehabFeatureExtractor()
        self.rec = RecoveryIntelligenceEngine()
        self.dev = DeviationAnalysisEngine()
        self.patient_id = patient_id
        self.exercise = exercise

    def analyze_frame(self, frame):
        """
        The ONLY method your teammate needs to call.
        Input: BGR frame (from OpenCV)
        Output: JSON-ready dictionary
        """
        # Convert frame
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.mp_pose.process(image_rgb)
        
        # Default empty response if no pose detected
        if not results.pose_landmarks:
            return {
                "status": "WAITING_FOR_SETUP",
                "rep_count": 0, "rom": 0.0, "movement_quality": 0.0,
                "recovery_score": 0.0, "recovery_deviation": 0.0,
                "trend": "N/A", "recommendation": "Please stand back and ensure full leg is visible."
            }
            
        # Run AI Pipeline
        joints = self.ai.extract_joints(results.pose_landmarks.landmark)
        
        if joints is None:
            return {
                "status": "WAITING_FOR_SETUP",
                "rep_count": 0, "rom": 0.0, "movement_quality": 0.0,
                "recovery_score": 0.0, "recovery_deviation": 0.0,
                "trend": "N/A", "recommendation": "Please ensure full leg is visible."
            }
            
        feat = self.ai.process_frame(joints[0], joints[1], joints[2])
        ris = self.rec.calculate_ris(feat['rom'], feat['movement_quality'], feat['rep_count'], 5, 3)
        analysis = self.dev.analyze_trajectory(ris, 65.0, 70.0)
        
        # Return standardized data contract
        return {
            "status": self.ai.state,
            "rep_count": feat['rep_count'],
            "rom": feat['rom'],
            "movement_quality": feat['movement_quality'],
            "recovery_score": ris,
            "recovery_deviation": analysis['deviation'],
            "trend": analysis['trend'],
            "recommendation": analysis['recommendation'],
            "timestamp": datetime.now().isoformat(),
            "patient_id": self.patient_id,
            "exercise": self.exercise
        }