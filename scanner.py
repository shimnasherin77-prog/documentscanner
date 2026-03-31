import cv2
import numpy as np
from PIL import Image

# ---------- FUNCTION: reorder points ----------
def reorder(points):
    points = points.reshape((4, 2))
    new_points = np.zeros((4, 1, 2), dtype=np.int32)

    add = points.sum(1)
    new_points[0] = points[np.argmin(add)]
    new_points[3] = points[np.argmax(add)]

    diff = np.diff(points, axis=1)
    new_points[1] = points[np.argmin(diff)]
    new_points[2] = points[np.argmax(diff)]

    return new_points

# ---------- LOAD IMAGE ----------
image = cv2.imread("image.png")

if image is None:
    print("Image not found!")
    exit()

image = cv2.resize(image, (600, 800))
original = image.copy()

# ---------- PREPROCESS ----------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)

# ---------- FIND DOCUMENT ----------
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)

doc = None
for c in contours:
    approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    if len(approx) == 4:
        doc = approx
        break

if doc is None:
    print("Document not detected!")
    exit()

# ---------- PERSPECTIVE TRANSFORM ----------
doc = reorder(doc)

pts1 = np.float32(doc)
pts2 = np.float32([[0, 0], [600, 0], [0, 800], [600, 800]])

matrix = cv2.getPerspectiveTransform(pts1, pts2)
warped = cv2.warpPerspective(original, matrix, (600, 800))

# ---------- THRESHOLD (SCAN EFFECT) ----------
gray_warp = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

thresh = cv2.adaptiveThreshold(
    gray_warp, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11, 2
)

# ---------- SAVE OUTPUT ----------
cv2.imwrite("scanned_output.png", thresh)

# Convert to PDF
img = Image.open("scanned_output.png").convert("RGB")
img.save("scanned_output.pdf")

# ---------- DISPLAY ----------
cv2.imshow("Original", image)
cv2.imshow("Edges", edges)
cv2.imshow("Scanned", thresh)

cv2.waitKey(0)
cv2.destroyAllWindows()