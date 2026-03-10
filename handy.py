import cv2
import mediapipe as mp
import numpy as np
import math
import os
import time

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)
canvas = None
prev_point = None
smooth_point = None  # for smoothing pen

# Pen/Eraser settings
PEN_SIZE = 8
ERASER_SIZE = 20
ERASER_SCALE = 0.95
SMOOTHING = 0.3  # low-pass filter factor

# Color palette
palette_colors = [
    (255,0,0),
    (0,255,0),
    (0,0,255),
    (0,255,255),
    (255,0,255),
    (255,255,0)
]
selected_color = (255,0,0)
hover_color_index = None

# Hand skeleton connections
connections = [
(0,1),(1,2),(2,3),(3,4),
(0,5),(5,6),(6,7),(7,8),
(5,9),(9,10),(10,11),(11,12),
(9,13),(13,14),(14,15),(15,16),
(13,17),(17,18),(18,19),(19,20),
(0,17)
]

def distance(a,b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def smooth_move(prev, current, alpha=SMOOTHING):
    if current is None:
        return prev
    if prev is None:
        return current
    x = int(prev[0]*(1-alpha) + current[0]*alpha)
    y = int(prev[1]*(1-alpha) + current[1]*alpha)
    return (x,y)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)
    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    h,w,_ = frame.shape

    # Gesture flags
    left_fist = False
    left_palm = False
    right_index = None
    right_palm_center = None
    right_palm_size = None

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmarks, hand_type in zip(result.multi_hand_landmarks, result.multi_handedness):
            label = hand_type.classification[0].label
            points = [(int(lm.x*w), int(lm.y*h)) for lm in hand_landmarks.landmark]

            # Draw hand skeleton
            for c in connections:
                cv2.line(frame, points[c[0]], points[c[1]], (0,255,0), 2)

            thumb = points[4]
            index = points[8]
            palm = points[0]

            if label=="Left":
                # Detect fist
                tips=[points[8],points[12],points[16],points[20]]
                closed = sum(distance(tip,palm)<80 for tip in tips)
                if closed>=3:
                    left_fist=True
                else:
                    # Detect palm out → color palette
                    extended = sum(distance(points[i],palm)>120 for i in [4,8,12,16,20])
                    if extended>=4:
                        left_palm=True

            if label=="Right":
                right_index = index
                # Detect right palm
                extended = sum(distance(points[i],palm)>120 for i in [4,8,12,16,20])
                if extended>=4:
                    right_palm_center = palm
                    right_palm_size = int(max([distance(palm,p) for p in points])*ERASER_SCALE)

    # Palette (left palm out)
    if left_palm:
        hover_color_index = None
        if right_index:
            cx, cy = points[0]  # left hand palm
            spacing = 70
            for i,color in enumerate(palette_colors):
                x = cx + i*spacing
                y = cy
                size = 18
                if distance((x,y), right_index)<30:
                    size = 28
                    hover_color_index=i
                cv2.circle(frame,(x,y),size,color,-1)
    else:
        if hover_color_index is not None:
            selected_color = palette_colors[hover_color_index]
            hover_color_index=None

    # Pen drawing (right index, smooth)
    if right_index and not left_fist and not left_palm:
        smooth_point = smooth_move(smooth_point, right_index)
        if prev_point is None:
            prev_point = smooth_point
        if smooth_point is not None:
            cv2.line(canvas, prev_point, smooth_point, selected_color, PEN_SIZE, cv2.LINE_AA)
            prev_point = smooth_point
    else:
        prev_point = None
        smooth_point = None

    # Erase with left fist
    if left_fist:
        if right_palm_center and right_palm_size:
            cv2.circle(canvas, right_palm_center, right_palm_size, (0,0,0), -1)
            cv2.circle(frame, right_palm_center, right_palm_size, (255,200,0), 2)
        elif right_index:
            cv2.circle(canvas, right_index, ERASER_SIZE, (0,0,0), -1)
            cv2.circle(frame, right_index, ERASER_SIZE, (255,200,0), 2)

    # Merge canvas with camera
    combined = cv2.add(frame, canvas)
    cv2.imshow("Air Draw", combined)

    key = cv2.waitKey(1) & 0xFF

    # Clear canvas
    if key == ord("c"):
        canvas = np.zeros_like(frame)

    # Screenshot
    if key == ord("o"):
        timestamp = int(time.time()*1000)
        filename = f"screenshot_{timestamp}.png"
        cv2.imwrite(filename, combined)
        full_path = os.path.abspath(filename)
        print(f"Saved screenshot: {full_path}")

    # Exit
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
