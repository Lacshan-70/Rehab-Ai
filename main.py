# main.py
import cv2
from ai.engine import RehabAIEngine

def main():
    # 1. Initialize the AI Engine (The only component you need)
    engine = RehabAIEngine(patient_id="P001", exercise="Knee_Flexion")
    
    # 2. Setup Camera
    cap = cv2.VideoCapture(0)
    
    print("AI Engine running. Press 'q' to quit.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # 3. Analyze frame (This handles MediaPipe, Kinematics, RIS, and Logging)
        data = engine.analyze_frame(frame)
        
        # 4. Print the JSON data (for your teammate/logs)
        print(data)
        
        # 5. Optional: Show camera feed
        cv2.imshow('RehabAI Production Engine', frame)
        
        if cv2.waitKey(1) == ord('q'): 
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()