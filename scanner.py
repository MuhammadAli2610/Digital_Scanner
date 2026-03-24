import cv2
import numpy as np

# ---------------- Step 1: Load Image ----------------
img = cv2.imread("image.png")
if img is None:
    print("Error: Image not found")
    exit()

img = cv2.resize(img, (600, 800))

# ---------------- Step 2: Grayscale ----------------
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ---------------- Step 3: Denoise ----------------
blur = cv2.GaussianBlur(gray, (3, 3), 0)

# ---------------- Step 4: Adaptive Threshold ----------------
# Converts to clean black-and-white scanned look
scan = cv2.adaptiveThreshold(
    blur, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    blockSize=25,  # Tuned for handwritten notebook content
    C=15
)

# ---------------- Step 5: Invert if mostly black ----------------
if np.mean(scan) < 127:
    scan = cv2.bitwise_not(scan)

# ---------------- Step 6: Optional sharpening ----------------
kernel = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]])
scan = cv2.filter2D(scan, -1, kernel)

# ---------------- Step 7: Show & Save ----------------
cv2.imshow("Scanned Document", scan)
cv2.waitKey(0)
cv2.destroyAllWindows()

cv2.imwrite("scanned_output.png", scan)
print("Saved as scanned_output.png")