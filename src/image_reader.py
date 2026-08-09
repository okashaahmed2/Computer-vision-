import cv2

# Read Image
image = cv2.imread("images/sample_digit.png")

# Check Image Loaded
if image is None:
    print("Image Not Found!")

else:

    print("Image Loaded Successfully!")

    print("Shape :", image.shape)

    print("Height :", image.shape[0])

    print("Width :", image.shape[1])

    print("Channels :", image.shape[2])

    cv2.imshow("Original Image", image)

    cv2.waitKey(0)

    cv2.destroyAllWindows()