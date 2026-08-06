import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# Camera initialize
cap = cv2.VideoCapture(0)

# MediaPipe Hands - सही तरीका
hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils  # Drawing के लिए

# Drawing variables
points = deque(maxlen=2048)
canvas = None
prev_point = None

print("Air Writing शुरू! 'C' = Clear, 'Q' = Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror effect
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Canvas initialize
    if canvas is None:
        canvas = np.zeros_like(frame)

    # Process hand
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    current_point = None

    # Hand detect हो तो index finger track करो
    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        
        # Index finger tip (landmark 8)
        index_finger = hand_landmarks.landmark[8]
        x, y = int(index_finger.x * w), int(index_finger.y * h)
        current_point = (x, y)

        # Green circle finger पर
        cv2.circle(frame, current_point, 10, (0, 255, 0), -1)
        
        # Hand landmarks draw करो (optional)
        mp_draw.draw_landmarks(frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)

        # Line बनाओ previous point से
        if prev_point is not None:
            cv2.line(canvas, prev_point, current_point, (0, 0, 255), 8)  # Red line

        prev_point = current_point
    else:
        prev_point = None

    # Frame + Canvas combine
    output = cv2.addWeighted(frame, 0.7, canvas, 0.3, 0)

    # Instructions
    cv2.putText(output, "Air Writing - C=Clear, Q=Quit", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(output, "Index finger use करो!", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("🖐️ Air Writing", output)

    # Controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord('c') or key == ord('C'):
        canvas = np.zeros_like(frame)
        print("Canvas cleared!")
    elif key == ord('q') or key == ord('Q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Thanks!")