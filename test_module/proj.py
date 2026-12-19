# Import necessary libraries
import cv2
import pandas as pd
from datetime import datetime

# Initialize static background and motion tracking variables
static_back = None
motion_list = [None, None]
time = []

# Create a DataFrame to store motion start and end times
df = pd.DataFrame(columns=["Start", "End"])

# Capture video from the webcam
video = cv2.VideoCapture(0)

# Infinite loop for processing video frames
while True:
    # Read a frame from the video
    check, frame = video.read()
    
    # Initialize motion status
    motion = 0
    
    # Convert the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to the grayscale image
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    # If static background is None, set it to the current frame
    if static_back is None:
        static_back = gray
        continue

    # Calculate the difference between the static background and current frame
    diff_frame = cv2.absdiff(static_back, gray)

    # Apply threshold to get a binary image
    thresh_frame = cv2.threshold(diff_frame, 30, 255, cv2.THRESH_BINARY)[1]
    thresh_frame = cv2.dilate(thresh_frame, None, iterations=2)

    # Find contours of the moving objects
    cnts, _ = cv2.findContours(thresh_frame.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Loop through contours and filter them based on area
    for contour in cnts:
        if cv2.contourArea(contour) < 10000:
            continue
        motion = 1

        # Draw a bounding rectangle around the detected object
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

    # Append the motion status to the motion_list
    motion_list.append(motion)
    motion_list = motion_list[-2:]

    # Record start time of motion
    if motion_list[-1] == 1 and motion_list[-2] == 0:
        time.append(datetime.now())

    # Record end time of motion
    if motion_list[-1] == 0 and motion_list[-2] == 1:
        time.append(datetime.now())

    # Display the processed frames
    cv2.imshow("Gray Frame", gray)
    cv2.imshow("Difference Frame", diff_frame)
    cv2.imshow("Threshold Frame", thresh_frame)
    cv2.imshow("Color Frame", frame)

    # Exit the loop when 'q' is pressed
    key = cv2.waitKey(1)
    if key == ord('q'):
        if motion == 1:
            time.append(datetime.now())
        break

# Log motion times into the DataFrame
for i in range(0, len(time), 2):
    df.loc[len(df)] = [time[i], time[i + 1]]

# Save the DataFrame to a CSV file
df.to_csv("Time_of_movements.csv")

# Release the video capture object and close all OpenCV windows
video.release()
cv2.destroyAllWindows()
