import cv2
import mediapipe as mp
from ai.engine import RehabAIEngine

def main():
    # 1. Initialize AI Engine
    engine = RehabAIEngine(patient_id="P001", exercise="Knee_Flexion")
    
    # 2. Setup Camera
    cap = cv2.VideoCapture(0)
    
    # Transparency factor (0.4 means 40% opacity)
    alpha = 0.4 
    
    print("Transparent UI Mode Active. Press 'q' to quit.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # 3. Analyze frame
        data = engine.analyze_frame(frame)
        
        # 4. Create Transparent UI Overlay
        overlay = frame.copy()
        
        # Draw the rectangle on the overlay layer
        cv2.rectangle(overlay, (0, 0), (500, 200), (0, 0, 0), -1) 
        
        # Blend the overlay with the original frame
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # 5. Draw Text (on top of the blended frame)
        status_color = (0, 0, 255) if data['status'] == "WAITING_FOR_SETUP" else (0, 255, 0)
        
        # Line 1: Status
        cv2.putText(frame, f"STATUS: {data['status']}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2, cv2.LINE_AA)
        
        # Line 2: Metrics
        cv2.putText(frame, f"ROM: {data['rom']} deg | Reps: {data['rep_count']}", (20, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Line 3: AI Analysis
        cv2.putText(frame, f"TREND: {data['trend']}", (20, 150), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        
        # Show feed
        cv2.imshow('RehabAI Production Engine', frame)
        
        if cv2.waitKey(1) == ord('q'): 
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()