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
EYE_AR_THRESH = float(os.getenv("EYE_AR_THRESH", 0.25))
EYE_AR_CONSEC_FRAMES = int(os.getenv("EYE_AR_CONSEC_FRAMES", 3))  # Lower because we are skipping frames!
SKIP_FRAMES = int(os.getenv("SKIP_FRAMES", 4))           # Process 1 frame, skip 4

# --- SETUP ---
GPIO.setmode(GPIO.BCM)
GPIO.setup(RELAY_PIN, GPIO.OUT)
GPIO.output(RELAY_PIN, GPIO.LOW)

def get_cpu_temp():
    res = os.popen("vcgencmd measure_temp").readline()
    return float(res.replace("temp=","").replace("'C\n",""))

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# --- LOAD MODELS ---
print("[INFO] Loading models...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

vs = cv2.VideoCapture(0)
time.sleep(1.0)

COUNTER = 0
ALARM_ON = False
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

            for rect in rects:
                shape = predictor(gray, rect)
                shape = face_utils.shape_to_np(shape)

                leftEye = shape[lStart:lEnd]
                rightEye = shape[rStart:rEnd]
                leftEAR = eye_aspect_ratio(leftEye)
                rightEAR = eye_aspect_ratio(rightEye)
                ear = (leftEAR + rightEAR) / 2.0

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
                    
                # Visuals (Draw eyes)
                leftEyeHull = cv2.convexHull(leftEye)
                rightEyeHull = cv2.convexHull(rightEye)
                cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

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
