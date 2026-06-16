"""
Anti-Cheating Exam Detector
Author: S Yaswanth
Email: yaswanthsampathi@gmail.com
GitHub: https://github.com/yashu440/Anti-Cheating-Exam-Detector
Description: Real-time monitoring system to detect cheating during online examinations
"""

import cv2
import numpy as np
import datetime

# Initialize OpenCV's Haar Cascade for face detection (works without MediaPipe)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Initialize webcam
cap = cv2.VideoCapture(0)

# Load YOLO model for mobile phone detection (optional - if weights file exists)
import os
yolo_available = False
if os.path.exists("yolov4.weights") and os.path.exists("yolov4.cfg"):
    try:
        net = cv2.dnn.readNet("yolov4.weights", "yolov4.cfg")
        layer_names = net.getLayerNames()
        output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
        
        # Load COCO class labels
        with open("coco (2).names", "r") as f:
            classes = [line.strip() for line in f.readlines()]
        
        # Define the class ID for "cell phone" in COCO dataset
        CELL_PHONE_CLASS_ID = 67  # "cell phone" is class 67 in COCO
        yolo_available = True
        print("YOLO model loaded successfully - phone detection enabled")
    except Exception as e:
        print(f"YOLO model could not be loaded: {e}")
        print("Phone detection disabled - only face detection will work")
else:
    print("YOLO weights file not found. Phone detection disabled.")
    print("Download yolov4.weights from: https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights")

# Initialize video writer
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = 20
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output.mp4", fourcc, fps, (frame_width, frame_height))

# Flag to indicate if cheating is detected
cheating_detected = False
frame_not_detected_for = 0  # Frames user has been out of screen
looking_away_frames = 0  # Frames user has been looking away
screenshot_count = 0  # Number of screenshots taken
max_screenshots = 4  # Max number of screenshots
malpractice_score = 0  # Score for malpractice detection
frame_count = 0  # Total frames processed

# Thresholds
LOOKING_AWAY_THRESHOLD = fps * 2  # 2 seconds of looking away
OUT_OF_SCREEN_THRESHOLD = fps * 5  # 5 seconds out of screen
SCORE_DECAY_RATE = 0.5  # Score decreases when no cheating detected


def detect_cheating(frame):
    global cheating_detected, frame_not_detected_for, looking_away_frames, malpractice_score, screenshot_count
    
    cheating_detected = False  # Reset for current frame
    
    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces using OpenCV
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    # Multiple faces detection
    if len(faces) > 1:
        print(" Cheating Detected: Multiple faces in the frame!")
        cv2.putText(frame, "ALERT: Multiple Faces!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cheating_detected = True
        malpractice_score += 10
    
    # Single face - check position and eyes
    elif len(faces) == 1:
        frame_not_detected_for = 0  # Reset counter when face is detected
        (x, y, w, h) = faces[0]
        
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Check if face is centered (looking at screen)
        frame_height, frame_width = frame.shape[:2]
        face_center_x = x + w // 2
        face_center_y = y + h // 2
        
        # Draw center indicator
        cv2.circle(frame, (face_center_x, face_center_y), 5, (255, 0, 0), -1)
        
        # If face is too far to the edges, user might be looking away
        if face_center_x < frame_width * 0.3 or face_center_x > frame_width * 0.7:
            looking_away_frames += 1
            if looking_away_frames > LOOKING_AWAY_THRESHOLD:
                print(" Cheating Detected: User looking away from screen!")
                cv2.putText(frame, "ALERT: Looking Away!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cheating_detected = True
                malpractice_score += 5
        else:
            looking_away_frames = max(0, looking_away_frames - 2)  # Reset gradually
        
        # Detect eyes to confirm user is looking at screen
        roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 5)
        
        if len(eyes) >= 2:
            # Both eyes detected - user is attentive
            cv2.putText(frame, "Status: Attentive", (10, frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            # Decrease malpractice score when behaving well
            malpractice_score = max(0, malpractice_score - SCORE_DECAY_RATE)
        elif len(eyes) == 0:
            # No eyes detected - might be looking away or eyes closed
            cv2.putText(frame, "Warning: Eyes not visible", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    
    # No face detected
    elif len(faces) == 0:
        frame_not_detected_for += 1
        cv2.putText(frame, "Warning: No Face Detected!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        
        # If out of frame for too long
        if frame_not_detected_for > OUT_OF_SCREEN_THRESHOLD:
            print(" Cheating Detected: User out of screen for too long!")
            cv2.putText(frame, "ALERT: User Out of Screen!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cheating_detected = True
            malpractice_score += 15

    # Detect mobile phones using YOLO (only if available)
    if yolo_available:
        height, width, channels = frame.shape
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        # Process YOLO outputs
        class_ids = []
        confidences = []
        boxes = []
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                # Filter for cell phone detection
                if class_id == CELL_PHONE_CLASS_ID and confidence > 0.5:
                    # Get bounding box coordinates
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    # Rectangle coordinates
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # Apply non-max suppression to remove overlapping boxes
        if len(boxes) > 0:
            indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

            # Draw bounding boxes and labels for mobile phones
            if len(indices) > 0:
                for i in indices:
                    box = boxes[i]
                    x, y, w, h = box
                    label = f"Cell Phone: {confidences[i]:.2f}"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    print(" Cheating Detected: Mobile phone in the frame!")
                    cv2.putText(frame, "ALERT: Mobile Phone Detected!", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cheating_detected = True
                    malpractice_score += 20

    # Display malpractice score with color coding
    score_color = (0, 255, 0)  # Green
    risk_level = "Normal"
    
    if malpractice_score >= 100:
        score_color = (0, 0, 255)  # Red
        risk_level = "CRITICAL"
    elif malpractice_score >= 50:
        score_color = (0, 140, 255)  # Orange
        risk_level = "HIGH"
    elif malpractice_score >= 25:
        score_color = (0, 255, 255)  # Yellow
        risk_level = "MEDIUM"
    
    cv2.putText(frame, f"Risk: {risk_level} | Score: {int(malpractice_score)}", (10, frame.shape[0] - 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, score_color, 2)

    return frame


# Check if webcam is accessible
if not cap.isOpened():
    print(" Error: Could not access webcam. Please check your camera connection.")
    exit(1)

print(" Anti-Cheating Exam Detector Started")
print(" Camera initialized successfully")
print(" Press 'q' to quit")
print(" Monitoring started...\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print(" Error: Failed to read frame from camera")
        break
    
    frame_count += 1
    
    # Detect cheating
    frame = detect_cheating(frame)
    
    # Take screenshot when cheating is detected
    if cheating_detected and screenshot_count < max_screenshots:
        screenshot_path = f"cheating_proof_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(screenshot_path, frame)
        print(f"📸 Screenshot saved: {screenshot_path}")
        screenshot_count += 1
        
        # Stop if maximum screenshots reached
        if screenshot_count >= max_screenshots:
            print(f"\n  Maximum screenshots ({max_screenshots}) reached. Stopping...")
            break

    # Write the frame to the video file
    out.write(frame)

    # Display frame info
    cv2.putText(frame, f"Frame: {frame_count} | Screenshots: {screenshot_count}/{max_screenshots}", 
                (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Show the video feed
    cv2.imshow("Anti-Cheating Exam Detector - S Yaswanth", frame)

    # Stop recording with the "q" key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\n Exam monitoring stopped by user")
        break

# Release resources
print("\n Releasing resources...")
cap.release()
out.release()
cv2.destroyAllWindows()

print(f" Monitoring session completed")
print(f" Final Malpractice Score: {int(malpractice_score)}")
print(f" Total screenshots taken: {screenshot_count}")
print(f" Video saved as: output.mp4")
print("Thank you for using Anti-Cheating Exam Detector!")
