import cv2
import numpy as np
import sys
import json  # Added for the API payload export

# Import all custom modular layers of RehabAI
from feature_extractor import RehabFeatureExtractor
from recovery_engine import RecoveryIntelligenceEngine
from deviation_engine import DeviationAnalysisEngine

try:
    import mediapipe as mp
    from mediapipe.python.solutions import pose as mp_pose_mod
    from mediapipe.python.solutions import drawing_utils as mp_drawing_mod

    mp_pose = mp_pose_mod.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    mp_drawing = mp_drawing_mod
except Exception as e:
    print(f"\n🛑 CRITICAL ERROR: {e}")
    sys.exit(1)

def main():
    cap = cv2.VideoCapture(0) 
    
    # Initialize the entire AI Stack
    ai_engine = RehabFeatureExtractor(target_rom=130.0, flexion_threshold=120.0, extension_threshold=160.0)
    recovery_engine = RecoveryIntelligenceEngine(target_rom=130.0)
    deviation_engine = DeviationAnalysisEngine()
    
    # Clinical Variables for MVP Demonstration
    TARGET_REPS = 5
    REPORTED_PAIN = 3
    YESTERDAY_SCORE = 65.0   # Mock historical baseline
    EXPECTED_SCORE = 70.0    # Mock targeted recovery checkpoint
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = mp_pose.process(image)
        
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        if results.pose_landmarks:
            try:
                landmarks = results.pose_landmarks.landmark
                
                # 1. Coordinate Extraction
                hip = ai_engine.extract_from_mediapipe(landmarks, [mp_pose_mod.PoseLandmark.RIGHT_HIP.value])[0]
                knee = ai_engine.extract_from_mediapipe(landmarks, [mp_pose_mod.PoseLandmark.RIGHT_KNEE.value])[0]
                ankle = ai_engine.extract_from_mediapipe(landmarks, [mp_pose_mod.PoseLandmark.RIGHT_ANKLE.value])[0]
                
                # 2. Movement Calculations
                features = ai_engine.process_frame(hip, knee, ankle)
                
                # 3. Score Synthesis
                ris_score = recovery_engine.calculate_ris(
                    max_rom=features['rom'],
                    movement_quality=features['movement_quality'],
                    completed_reps=features['rep_count'],
                    target_reps=TARGET_REPS,
                    pain_rating=REPORTED_PAIN
                )
                
                # 4. Trajectory Deviation Analysis
                analysis = deviation_engine.analyze_trajectory(
                    today_ris=ris_score,
                    yesterday_ris=YESTERDAY_SCORE,
                    expected_ris=EXPECTED_SCORE
                )

                # 5. Construct the API Payload for Backend Consumption
                short_rec = analysis['recommendation'].split('.')[0] + "." # Grabs just the first sentence
                
                api_payload = {
                    "status": ai_engine.state,
                    "rep_count": features['rep_count'],
                    "rom": features['rom'],
                    "recovery_score": ris_score,
                    "recovery_deviation": analysis['deviation'],
                    "trend": analysis['trajectory_status'],
                    "recommendation": short_rec
                }
                
                # Print the JSON to the terminal so your teammate can see the data stream
                print(json.dumps(api_payload))
                
                # --- PROFESSIONAL REAL-TIME HUD ---
                # Rendering joint angles directly to the knee
                knee_px = tuple(np.multiply(knee[:2], [640, 480]).astype(int))
                cv2.putText(image, f"{features['angle']} deg", knee_px, 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                
                # Core Metrics Display Board (Made slightly taller to fit everything)
                cv2.rectangle(image, (10, 10), (360, 260), (0, 0, 0), -1)
                cv2.putText(image, "RehabAI - Core Intelligent Loop", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                cv2.putText(image, f"Status: {ai_engine.state}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                cv2.putText(image, f"Reps: {features['rep_count']} / {TARGET_REPS}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(image, f"Current ROM: {features['rom']} deg", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                
                # Highlight recovery stats with analytical indicator colors
                r_color = (0, 255, 0) if analysis['clinical_indicator'] == "ON_TRACK" else ((0, 255, 255) if analysis['clinical_indicator'] == "MODERATE_LAG" else (0, 0, 255))
                cv2.putText(image, f"Recovery Score: {ris_score}", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, r_color, 2)
                
                # CLINICAL TWEAKS APPLIED HERE:
                cv2.putText(image, f"Recovery Deviation: {analysis['deviation']}", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                cv2.putText(image, f"Recovery Status: {analysis['trajectory_status']}", (20, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                
                # Single, clean recommendation sentence
                cv2.rectangle(image, (10, 440), (630, 475), (0, 0, 0), -1)
                cv2.putText(image, f"Rec: {short_rec}", (20, 462), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            except Exception as e:
                pass 
            
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose_mod.POSE_CONNECTIONS)
        
        cv2.imshow('RehabAI - Movement Intelligence', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()