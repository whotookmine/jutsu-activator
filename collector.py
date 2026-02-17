import cv2
import time
import mediapipe as mp
import os
import csv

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

cap = cv2.VideoCapture(0)

# --- CONFIGURATION ---
DATA_FILE = "naruto_hand_data.csv"
SEAL_NAMES = {
    0: "Snake", 1: "Ram", 2: "Monkey", 
    3: "Boar", 4: "Horse", 5: "Tiger"
}
SAMPLES_PER_BURST = 50
COUNTDOWN_SECONDS = 3

# --- STATE VARIABLES ---
latest_result = None
recording = False
current_label = -1
counter = 0
countdown_start_time = 0 
is_counting_down = False # New state for countdown

# --- CSV INIT ---
if not os.path.exists(DATA_FILE):
    with open(DATA_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        header = ['label'] + [f'v{i}' for i in range(84)]
        writer.writerow(header)

def print_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
   global latest_result
   latest_result = result

options = HandLandmarkerOptions(
    num_hands=2,
    min_hand_detection_confidence=0.5,
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result)

cap = cv2.VideoCapture(0)

print("=== READY ===")
print("Press 0-5 to start countdown.")

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        frame_timestamp_ms = int(time.time() * 1000)
        landmarker.detect_async(mp_image, frame_timestamp_ms)

        # --- DRAWING & LOGIC ---
        if latest_result and latest_result.hand_landmarks:
            
            # 1. SORT HANDS (Fix: Use this sorted list for the loop!)
            sorted_hands = sorted(latest_result.hand_landmarks, key=lambda hand: hand[0].x)
            
            csv_data = [] # Store data for this specific frame

            for hand_landmarks in sorted_hands:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks, # Use proto_list, not the raw list
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style())

                # Prepare Data (Fix: Use 'hand_landmarks' variable correctly)
                base_x, base_y = hand_landmarks[0].x, hand_landmarks[0].y
                for lm in hand_landmarks:
                    csv_data.append(lm.x - base_x)
                    csv_data.append(lm.y - base_y)

            # --- COUNTDOWN & RECORDING LOGIC ---
            
            # Phase A: Counting Down
            if is_counting_down:
                elapsed = time.time() - countdown_start_time
                time_left = int(COUNTDOWN_SECONDS - elapsed) + 1
                
                if time_left > 0:
                    # Draw big countdown text
                    cv2.putText(frame, str(time_left), (300, 250), 
                                cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 5)
                else:
                    # Countdown finished, start recording
                    is_counting_down = False
                    recording = True
                    counter = 0

            # Phase B: Recording
            elif recording:
                cv2.putText(frame, f"RECORDING {SEAL_NAMES[current_label]}... {counter}/{SAMPLES_PER_BURST}", 
                           (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                if len(csv_data) == 84:
                    with open(DATA_FILE, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([current_label] + csv_data)
                    counter += 1
                    time.sleep(0.05) # DELAY IS HERE
                else:
                     cv2.putText(frame, "NEED 2 HANDS", (50, 80), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                if counter >= SAMPLES_PER_BURST:
                    recording = False
                    print(f"Finished {SEAL_NAMES[current_label]}")

        cv2.imshow('Naruto Collector', frame)
        
        # --- KEY CONTROLS (Fix: Capture the key first) ---
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break

        # Start Trigger: If not busy, start countdown
        if not recording and not is_counting_down and 48 <= key <= 53:
            current_label = key - 48
            is_counting_down = True
            countdown_start_time = time.time()
            print(f"Countdown started for {SEAL_NAMES[current_label]}...")

    cap.release()
    cv2.destroyAllWindows()