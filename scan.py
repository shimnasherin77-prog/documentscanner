import cv2
import numpy as np

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Resize frame
    frame = cv2.resize(frame, (600, 800))
    original = frame.copy()

    # Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blur, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    doc = None
    for c in contours:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4:
            doc = approx
            break

    # Draw boundary
    if doc is not None:
        cv2.drawContours(frame, [doc], -1, (0, 255, 0), 2)

    # Show camera
    cv2.imshow("Webcam Scanner", frame)
    cv2.imshow("Edges", edges)

    key = cv2.waitKey(1)

    # Press 's' to scan
    if key == ord('s') and doc is not None:
        x, y, w, h = cv2.boundingRect(doc)
        cropped = original[y:y+h, x:x+w]

        # Convert to grayscale
        crop_gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)

        # Threshold
        thresh = cv2.adaptiveThreshold(
            crop_gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )

        # Save output
        cv2.imwrite("webcam_scan.jpg", thresh)
        print("Scanned document saved!")

    # Press 'q' to quit
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()