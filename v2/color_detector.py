import cv2
import config


def get_pixels_per_cm(hsv_frame):
    """
    Look for the reference object (defined in config.py) in the frame.
    If found, calculate how many pixels correspond to 1 cm using its
    known real-world width.
    Returns None if the reference object isn't visible.
    """
    mask = cv2.inRange(hsv_frame, config.REFERENCE_COLOR_LOWER, config.REFERENCE_COLOR_UPPER)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Assume the largest matching blob is the reference object
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < config.MIN_CONTOUR_AREA:
        return None

    x, y, w, h = cv2.boundingRect(largest)
    pixels_per_cm = w / config.REFERENCE_WIDTH_CM
    return pixels_per_cm


def detect_colored_objects(frame, hsv_frame, pixels_per_cm):
    """
    Detect the target color object(s), draw bounding boxes, and label
    each with its real-world size in cm (if pixels_per_cm is known),
    otherwise fall back to pixel size.
    """
    mask = cv2.inRange(hsv_frame, config.TARGET_COLOR_LOWER, config.TARGET_COLOR_UPPER)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in contours:
        if cv2.contourArea(c) < config.MIN_CONTOUR_AREA:
            continue

        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        if pixels_per_cm:
            width_cm = w / pixels_per_cm
            height_cm = h / pixels_per_cm
            label = f"{width_cm:.1f}cm x {height_cm:.1f}cm"
        else:
            label = f"{w}px x {h}px (no reference found)"

        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    return frame