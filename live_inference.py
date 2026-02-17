import cv2
import mediapipe as mp
import pickle
import numpy as np
import time

# --- CONFIG ---
# MUST match the ID-to-Label mapping you used in training
SEAL_LABELS = {
    0: "Snake", 
    1: "Ram", 
    2: "Monkey", 
    3: "Boar", 
    4: "Horse", 
    5: "Tiger"
}

# --- LOAD THE BRAIN ---
try:
    with open('jutsu_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully!")
except FileNotFoundError:
    print("ERROR: jutsu_model.pkl not found. Did you run train_model.py?")
    exit()

# --- SETUP ---
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

# Create a hand landmarker instance with the live stream mode:
def print_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
   global latest_result
   latest_result = result

options = HandLandmarkerOptions(
    num_hands=2,
    min_hand_detection_confidence=0.5,
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result)

# --- STATE VARIABLES ---
latest_result = None

cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # Flip for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Convert to mp.Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        
        frame_timestamp_ms = int(time.time() * 1000)
        landmarker.detect_async(mp_image, frame_timestamp_ms)

        prediction_text = "Unknown / Waiting"
        color = (200, 200, 200) # Gray

        if latest_result and latest_result.hand_landmarks:
            # 1. Sort hands (Left vs Right)
            sorted_hands = sorted(latest_result.hand_landmarks, key=lambda hand: hand[0].x)

            if len(sorted_hands) == 2:
                # 2. Extract Data
                input_data = []
                for hand_landmarks in sorted_hands:
                    # Draw skeleton
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks, # Use proto_list, not the raw list
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style())
                    
                    base_x, base_y = hand_landmarks[0].x, hand_landmarks[0].y
                    
                    for lm in hand_landmarks:
                        input_data.append(lm.x - base_x)
                        input_data.append(lm.y - base_y)

                # 3. Predict!
                input_data = np.array([input_data]) 
                
                try:
                    prediction_id = model.predict(input_data)[0]
                    prediction_text = SEAL_LABELS[prediction_id]
                    color = (0, 255, 0)
                    
                    probs = model.predict_proba(input_data)[0]
                    confidence = probs[prediction_id]
                    
                    if confidence < 0.7:
                        prediction_text = "Uncertain..."
                        color = (0, 165, 255) # Orange

                except Exception as e:
                    print(f"Prediction Error: {e}")

        # --- UI OVERLAY ---
        cv2.rectangle(frame, (0, 0), (300, 80), (0, 0, 0), -1)
        cv2.putText(frame, f"Jutsu: {prediction_text}", (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow('Naruto Jutsu Detector', frame)

        if cv2.waitKey(1) & 0xFF == 27: # ESC to exit
            break

cap.release()
cv2.destroyAllWindows()
