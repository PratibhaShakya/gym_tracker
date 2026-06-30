#!/usr/bin/env python3
# Single Arm with KNN posture classification + right-arm skeleton
# Updated: TF-Hub MoveNet Lightning + webcam/video auto logic

import cv2
import numpy as np
import pickle
import tensorflow as tf
import tensorflow_hub as hub
from math import atan2, degrees
import sys

# ---------------------------
# CONFIG
# ---------------------------
INPUT_SIZE = 192
VISIBILITY_THRESHOLD = 0.3

UP_ANGLE = 90
DOWN_ANGLE = 140
DEBOUNCE = 4

# IMPORTANT — EXACT SAME LANDMARK ORDER USED IN YOUR TRAINING
IMPORTANT_LMS = [
    "NOSE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "RIGHT_ELBOW",
    "LEFT_ELBOW",
    "RIGHT_WRIST",
    "LEFT_WRIST",
    "LEFT_HIP",
    "RIGHT_HIP",
]

# MoveNet map
MP_IDX = {
    0:"NOSE", 5:"LEFT_SHOULDER", 6:"RIGHT_SHOULDER",
    7:"LEFT_ELBOW", 8:"RIGHT_ELBOW",
    9:"LEFT_WRIST", 10:"RIGHT_WRIST",
    11:"LEFT_HIP", 12:"RIGHT_HIP"
}
NAME_TO_IDX = {v:k for k,v in MP_IDX.items()}

# ---------------------------
# LOAD KNN + SCALER + MOVENET (TF-HUB)
# ---------------------------
with open("./bicep_model/model/KNN_model.pkl", "rb") as f:
    knn = pickle.load(f)

with open("./bicep_model/model/input_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

print("Loading MoveNet Lightning from TF-Hub...")
movenet = hub.load("https://tfhub.dev/google/movenet/singlepose/lightning/3")
movenet = movenet.signatures["serving_default"]
print("TF-Hub MoveNet Loaded ✔")

# ---------------------------
# HELPERS
# ---------------------------
def movenet_detect(frame):
    img = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = tf.expand_dims(rgb, 0)
    rgb = tf.cast(rgb, tf.int32)         # TF-Hub MoveNet requires int32
    kp = movenet(rgb)['output_0'].numpy()[0][0]   # (17,3)
    return kp

def angle(a, b, c):
    a = np.array(a); b = np.array(b); c = np.array(c)
    ang = degrees(atan2(c[1]-b[1], c[0]-b[0]) -
                  atan2(a[1]-b[1], a[0]-b[0]))
    ang = abs(ang)
    return 360-ang if ang > 180 else ang

def build_features(kp):
    row = []
    for lm in IMPORTANT_LMS:
        idx = NAME_TO_IDX[lm]
        y, x, v = kp[idx]   # MoveNet TF-Hub also gives [y,x,score]
        row += [float(x), float(y), 0.0, float(v)]
    return np.array(row).reshape(1, -1)

def draw_right_arm(frame, kp):
    h, w = frame.shape[:2]

    joints = [6, 8, 10, 12]  # shoulder, elbow, wrist, hip
    for j in joints:
        y, x, v = kp[j]
        if v > VISIBILITY_THRESHOLD:
            cv2.circle(frame, (int(x*w), int(y*h)), 7, (0,255,255), -1)

    pairs = [(6,8), (8,10), (6,12)]
    for a, b in pairs:
        if kp[a][2] > VISIBILITY_THRESHOLD and kp[b][2] > VISIBILITY_THRESHOLD:
            x1,y1 = int(kp[a][1]*w), int(kp[a][0]*h)
            x2,y2 = int(kp[b][1]*w), int(kp[b][0]*h)
            cv2.line(frame, (x1,y1), (x2,y2), (255,255,0), 3)

# ---------------------------
# VIDEO SOURCE (AUTO: webcam if no path)
# ---------------------------
video_path = None
if len(sys.argv) > 1:
    video_path = sys.argv[1]

use_webcam = (video_path is None or str(video_path).strip()=="")

if use_webcam:
    print("Using webcam...")
    cap = cv2.VideoCapture(0)
else:
    print(f"Using video file: {video_path}")
    cap = cv2.VideoCapture(video_path)

# ---------------------------
# MAIN LOOP
# ---------------------------
cv2.namedWindow("Bicep Counter", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Bicep Counter", 1400, 900)

stage = "down"
reps = 0
debounce = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    kp = movenet_detect(frame)

    RS = kp[6]; RE = kp[8]; RW = kp[10]

    angle_val = None
    if RS[2] > 0.3 and RE[2] > 0.3 and RW[2] > 0.3:
        angle_val = angle((RS[1], RS[0]),
                          (RE[1], RE[0]),
                          (RW[1], RW[0]))

    # --------------- KNN POSTURE CLASSIFICATION ---------------
    features = build_features(kp)
    scaled = scaler.transform(features)
    pred = knn.predict(scaled)[0]    # 0 = correct, 1 = incorrect

    # --------------- REP COUNTER ---------------
    if angle_val:
        if angle_val < UP_ANGLE and stage == "down":
            debounce += 1
            if debounce >= DEBOUNCE:
                stage = "up"; debounce = 0

        elif angle_val > DOWN_ANGLE and stage == "up":
            debounce += 1
            if debounce >= DEBOUNCE:
                stage = "down"
                reps += 1
                debounce = 0

    # --------------- DRAW UI ---------------
    draw_right_arm(frame, kp)

    if angle_val:
        cv2.putText(frame, f"Angle: {int(angle_val)}",
                    (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (255,255,255),2)

    cv2.putText(frame, f"Reps: {reps}",
                (10,100), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,255),2)

    if pred == 0:
        cv2.putText(frame, "Posture: Correct",
                    (10,150), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0,255,0),2)
    else:
        cv2.putText(frame, "Posture: Incorrect",
                    (10,150), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0,0,255),2)

    cv2.imshow("Bicep Counter", frame)

    if cv2.waitKey(1)&0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
