import cv2
import numpy as np
import pandas as pd
import csv
import os
import seaborn as sns
import tensorflow as tf
import tensorflow_hub as hub
import warnings
warnings.filterwarnings("ignore")

# -----------------------------------
# MoveNet Online Loader
# -----------------------------------
print("Loading MoveNet Lightning from TF-Hub...")
movenet = hub.load("https://tfhub.dev/google/movenet/singlepose/lightning/3")
movenet = movenet.signatures['serving_default']


# -----------------------------------
# IMPORTANT LANDMARKS (same as before)
# -----------------------------------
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

# Map MoveNet index → name
MOVENET_KEYPOINTS = {
    0: "NOSE",
    1: "LEFT_EYE",
    2: "RIGHT_EYE",
    3: "LEFT_EAR",
    4: "RIGHT_EAR",
    5: "LEFT_SHOULDER",
    6: "RIGHT_SHOULDER",
    7: "LEFT_ELBOW",
    8: "RIGHT_ELBOW",
    9: "LEFT_WRIST",
    10: "RIGHT_WRIST",
    11: "LEFT_HIP",
    12: "RIGHT_HIP",
    13: "LEFT_KNEE",
    14: "RIGHT_KNEE",
    15: "LEFT_ANKLE",
    16: "RIGHT_ANKLE",
}

# reverse map
NAME_TO_IDX = {v: k for k, v in MOVENET_KEYPOINTS.items()}

# -----------------------------------
# CSV Header Preparation
# -----------------------------------
HEADERS = ["label"]
for lm in IMPORTANT_LMS:
    HEADERS += [f"{lm.lower()}_x", f"{lm.lower()}_y", f"{lm.lower()}_z", f"{lm.lower()}_v"]


# -----------------------------------
# Utilities
# -----------------------------------
def rescale_frame(frame, percent=50):
    width = int(frame.shape[1] * percent / 100)
    height = int(frame.shape[0] * percent / 100)
    return cv2.resize(frame, (width, height))


def init_csv(path):
    """Create CSV if not exists."""
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADERS)


def movenet_detect(frame):
    """Return MoveNet keypoints list of dictionaries."""
    img = cv2.resize(frame, (192, 192))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    input_tensor = tf.convert_to_tensor(img, dtype=tf.int32)
    input_tensor = tf.expand_dims(input_tensor, axis=0)

    outputs = movenet(input_tensor)
    keypoints = outputs["output_0"].numpy()[0][0]  # (17,3)

    # convert to list of dicts
    kp_list = []
    for i in range(17):
        y, x, score = keypoints[i]
        kp_list.append({
            "x": float(x),
            "y": float(y),
            "z": 0.0,            # MoveNet has no depth
            "v": float(score)
        })
    return kp_list


def export_landmarks(dataset_path, keypoints, label):
    """Save keypoints to CSV in SAME format as Mediapipe dataset."""
    row = [label]

    for lm in IMPORTANT_LMS:
        idx = NAME_TO_IDX[lm]
        kp = keypoints[idx]
        row += [kp["x"], kp["y"], kp["z"], kp["v"]]

    # Write row
    with open(dataset_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def describe_dataset(path):
    df = pd.read_csv(path)
    print("\nDataset Summary:")
    print(df.head())
    print(df["label"].value_counts())
    print("Duplicates:", df.duplicated().sum())
    return df


def remove_duplicate_rows(path):
    df = pd.read_csv(path)
    df.drop_duplicates(inplace=True)
    df.to_csv(path, index=False)


# -----------------------------------
#  PART 1 — TRAIN DATA COLLECTION
# -----------------------------------
DATASET_PATH = "train.csv"
init_csv(DATASET_PATH)

cap = cv2.VideoCapture(r"C:\Users\DELL\Desktop\train_vid.mp4") #here insert the vid path
save_counts = 0

print("Collecting TRAIN data... Press C (correct), L (low back), Q (quit)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = rescale_frame(frame, 60)
    frame = cv2.flip(frame, 1)

    # MoveNet detection
    keypoints = movenet_detect(frame)

    # Draw keypoints
    h, w = frame.shape[:2]
    for kp in keypoints:
        if kp["v"] > 0.3:
            cx = int(kp["x"] * w)
            cy = int(kp["y"] * h)
            cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)

    cv2.putText(frame, f"Saved: {save_counts}", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    cv2.imshow("Train Collection", frame)

    k = cv2.waitKey(1) & 0xFF

    if k == ord("c"):
        export_landmarks(DATASET_PATH, keypoints, "C")
        save_counts += 1
    elif k == ord("l"):
        export_landmarks(DATASET_PATH, keypoints, "L")
        save_counts += 1
    elif k == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

remove_duplicate_rows(DATASET_PATH)
df = describe_dataset(DATASET_PATH)
sns.countplot(x='label', data=df)


# # -----------------------------------
# #  PART 2 — TEST DATA COLLECTION
# # -----------------------------------
# TEST_PATH = "test.csv"
# init_csv(TEST_PATH)

# cap = cv2.VideoCapture("../data/db_curl/bc_test_2.mp4")
# save_counts = 0

# print("\nCollecting TEST data... Press C, L, Q")

# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         break

#     frame = rescale_frame(frame, 60)
#     frame = cv2.flip(frame, 1)

#     keypoints = movenet_detect(frame)

#     # Draw keypoints
#     h, w = frame.shape[:2]
#     for kp in keypoints:
#         if kp["v"] > 0.3:
#             cx = int(kp["x"] * w)
#             cy = int(kp["y"] * h)
#             cv2.circle(frame, (cx, cy), 3, (255, 0, 0), -1)

#     cv2.putText(frame, f"Saved: {save_counts}", (30, 40),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

#     cv2.imshow("Test Collection", frame)

#     k = cv2.waitKey(1) & 0xFF

#     if k == ord("c"):
#         export_landmarks(TEST_PATH, keypoints, "C")
#         save_counts += 1
#     elif k == ord("l"):
#         export_landmarks(TEST_PATH, keypoints, "L")
#         save_counts += 1
#     elif k == ord("q"):
#         break

# cap.release()
# cv2.destroyAllWindows()

# remove_duplicate_rows(TEST_PATH)
# test_df = describe_dataset(TEST_PATH)
# sns.countplot(x='label', data=test_df)
