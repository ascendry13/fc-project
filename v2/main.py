import cv2
import face_detector
import color_detector

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW = faster/more reliable camera backend on Windows
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Press 's' to save an image, or 'q' to quit.")
print("Hold up your reference object (see config.py) to calibrate size measurement.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture video")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Face detection (from v1)
    frame = face_detector.detect_faces(frame, gray)

    # Color detection + real-world sizing
    pixels_per_cm = color_detector.get_pixels_per_cm(hsv)
    frame = color_detector.detect_colored_objects(frame, hsv, pixels_per_cm)

    cv2.imshow('fc-project v2', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        cv2.imwrite('detected_v2.png', frame)
        print("Image saved as 'detected_v2.png'")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()