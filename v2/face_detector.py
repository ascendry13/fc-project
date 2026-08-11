import cv2
import math
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=2,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Ordered list of landmark indices that trace the face outline (jaw + forehead).
# This comes from MediaPipe's FACEMESH_FACE_OVAL connection set, sorted into
# a continuous loop so we can draw it as one smooth outline.
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10
]

# Key landmark indices used for shape ratio math
FOREHEAD_LEFT = 103
FOREHEAD_RIGHT = 332
CHEEK_LEFT = 234
CHEEK_RIGHT = 454
JAW_LEFT = 172
JAW_RIGHT = 397
TOP_HEAD = 10
CHIN = 152


def _distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _classify_shape(landmarks, w, h):
    def pt(idx):
        lm = landmarks[idx]
        return (lm.x * w, lm.y * h)

    forehead_width = _distance(pt(FOREHEAD_LEFT), pt(FOREHEAD_RIGHT))
    cheek_width = _distance(pt(CHEEK_LEFT), pt(CHEEK_RIGHT))
    jaw_width = _distance(pt(JAW_LEFT), pt(JAW_RIGHT))
    face_length = _distance(pt(TOP_HEAD), pt(CHIN))

    length_to_width = face_length / cheek_width if cheek_width else 0
    jaw_to_cheek = jaw_width / cheek_width if cheek_width else 0
    forehead_to_cheek = forehead_width / cheek_width if cheek_width else 0

    if length_to_width > 1.5:
        return "Oblong"
    elif jaw_to_cheek > 0.9 and forehead_to_cheek > 0.9 and length_to_width < 1.3:
        return "Square"
    elif length_to_width < 1.25 and jaw_to_cheek > 0.85:
        return "Round"
    elif length_to_width >= 1.25 and jaw_to_cheek < 0.85:
        return "Oval"
    else:
        return "Heart"


def detect_faces(frame, gray=None):
    """
    Detect faces using MediaPipe, draw the actual face contour (not a box),
    and label it with an estimated face shape.
    """
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # Build the outline points in pixel coordinates
            outline_points = np.array(
                [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in FACE_OVAL_IDX],
                dtype=np.int32
            )

            # Draw the actual face-shaped contour
            cv2.polylines(frame, [outline_points], isClosed=True, color=(0, 255, 0), thickness=2)

            shape = _classify_shape(landmarks, w, h)

            # Put the label above the topmost point of the outline
            top_point = min(outline_points, key=lambda p: p[1])
            cv2.putText(frame, shape, (top_point[0] - 20, top_point[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return frame