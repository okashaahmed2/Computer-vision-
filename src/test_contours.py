import cv2


image = cv2.imread(
    "images/sample_digit.png"
)

gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

_, threshold = cv2.threshold(
    gray,
    127,
    255,
    cv2.THRESH_BINARY_INV
)

contours, _ = cv2.findContours(
    threshold,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

print("Number of contours:", len(contours))

for contour in contours:

    x, y, w, h = cv2.boundingRect(
        contour
    )

    print(
        "x:", x,
        "y:", y,
        "width:", w,
        "height:", h
    )