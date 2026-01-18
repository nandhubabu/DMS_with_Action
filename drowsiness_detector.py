import cv2
import dlib
import time
import os
from scipy.spatial import distance as dist
from imutils import face_utils
import RPi.GPIO as GPIO
from dotenv import load_dotenv

# --- CONFIGURATION ---
load_dotenv()
RELAY_PIN = int(os.getenv("RELAY_PIN", 17))
BUZZER_PIN = int(os.getenv("BUZZER_PIN", 23))
EYE_AR_THRESH = float(os.getenv("EYE_AR_THRESH", 0.25))
EYE_AR_CONSEC_FRAMES = int(os.getenv("EYE_AR_CONSEC_FRAMES", 3))
MOUTH_AR_THRESH = float(os.getenv("MOUTH_AR_THRESH", 0.70))
MOUTH_AR_CONSEC_FRAMES = int(os.getenv("MOUTH_AR_CONSEC_FRAMES", 20))
MAX_YAWN_COUNT = int(os.getenv("MAX_YAWN_COUNT", 5))
DISTRACTION_FRAMES = int(os.getenv("DISTRACTION_FRAMES", 20))
SKIP_FRAMES = int(os.getenv("SKIP_FRAMES", 4))           # Process 1 frame, skip 4

# --- SETUP ---
GPIO.setmode(GPIO.BCM)
GPIO.setup(RELAY_PIN, GPIO.OUT)
GPIO.setup(BUZZER_PIN, GPIO.OUT)
GPIO.output(RELAY_PIN, GPIO.LOW)
GPIO.output(BUZZER_PIN, GPIO.LOW)

def get_cpu_temp():
    res = os.popen("vcgencmd measure_temp").readline()
    return float(res.replace("temp=","").replace("'C\n",""))

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    # Compute the euclidean distances between the two sets of
    # vertical mouth landmarks (x, y)-coordinates
    A = dist.euclidean(mouth[2], mouth[10]) # 51, 59
    B = dist.euclidean(mouth[4], mouth[8])  # 53, 57

    # Compute the euclidean distance between the horizontal
    # mouth landmark (x, y)-coordinates
    C = dist.euclidean(mouth[0], mouth[6])  # 48, 54

    # Compute the mouth aspect ratio
    mar = (A + B) / (2.0 * C)
    return mar

# --- LOAD MODELS ---
print("[INFO] Loading models...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

vs = cv2.VideoCapture(0)
time.sleep(1.0)

COUNTER = 0
ALARM_ON = False
DISTRACTION_COUNTER = 0
YAWN_COUNTER = 0
TOTAL_YAWNS = 0
frame_counter = 0

print("[INFO] System Started.")

try:
    while True:
        ret, frame = vs.read()
        if not ret: break

        # 1. OPTIMIZATION: Resize strictly to 320x240
        frame = cv2.resize(frame, (320, 240))
        
        # 2. OPTIMIZATION: Only process every Nth frame
        if frame_counter % SKIP_FRAMES == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = detector(gray, 0)

            # --- DISTRACTION DETECTION ---
            if len(rects) == 0:
                DISTRACTION_COUNTER += 1
                if DISTRACTION_COUNTER >= DISTRACTION_FRAMES:
                    GPIO.output(BUZZER_PIN, GPIO.HIGH)
                    cv2.putText(frame, "DISTRACTION ALERT!", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                DISTRACTION_COUNTER = 0
                # Only turn off buzzer if not in Fatigue Alarm state
                if TOTAL_YAWNS < MAX_YAWN_COUNT:
                    GPIO.output(BUZZER_PIN, GPIO.LOW)

            for rect in rects:
                shape = predictor(gray, rect)
                shape = face_utils.shape_to_np(shape)

                leftEye = shape[lStart:lEnd]
                rightEye = shape[rStart:rEnd]
                mouth = shape[mStart:mEnd]
                
                leftEAR = eye_aspect_ratio(leftEye)
                rightEAR = eye_aspect_ratio(rightEye)
                ear = (leftEAR + rightEAR) / 2.0
                mar = mouth_aspect_ratio(mouth)

                # --- DROWSINESS (EYES) ---
                if ear < EYE_AR_THRESH:
                    COUNTER += 1
                    if COUNTER >= EYE_AR_CONSEC_FRAMES:
                        if not ALARM_ON:
                            GPIO.output(RELAY_PIN, GPIO.HIGH)
                            ALARM_ON = True
                else:
                    COUNTER = 0
                    ALARM_ON = False
                    GPIO.output(RELAY_PIN, GPIO.LOW)

                # --- YAWN DETECTION ---
                if mar > MOUTH_AR_THRESH:
                    YAWN_COUNTER += 1
                else:
                    if YAWN_COUNTER >= MOUTH_AR_CONSEC_FRAMES:
                        TOTAL_YAWNS += 1
                        # Trigger buzzer if fatigue threshold reached
                        if TOTAL_YAWNS >= MAX_YAWN_COUNT:
                            GPIO.output(BUZZER_PIN, GPIO.HIGH)
                    YAWN_COUNTER = 0

                # --- VISUALS ---
                leftEyeHull = cv2.convexHull(leftEye)
                rightEyeHull = cv2.convexHull(rightEye)
                mouthHull = cv2.convexHull(mouth)
                
                cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [mouthHull], -1, (0, 255, 0), 1)
                
                cv2.putText(frame, "Yawns: {}".format(TOTAL_YAWNS), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                if TOTAL_YAWNS >= MAX_YAWN_COUNT:
                     cv2.putText(frame, "DROWSINESS ALERT!", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 3. SAFETY: Check Temp every 100 frames
        if frame_counter % 100 == 0:
            temp = get_cpu_temp()
            if temp > 80.0:
                print(f"[WARNING] OVERHEATING: {temp}C")

        # Display (Optional - Disable this line for max speed)
        cv2.imshow("Drowsiness Detector", frame)
        
        frame_counter += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    pass
finally:
    GPIO.cleanup()
    vs.release()
    cv2.destroyAllWindows()
