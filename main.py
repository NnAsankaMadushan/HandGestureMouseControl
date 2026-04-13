import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import math
import numpy as np
import time

class HandDetector:
    def __init__(self, maxHands=1):
        self.maxHands = maxHands
        
        # Initialize MediaPipe HandLandmarker using the new Task API
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=self.maxHands,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.tipIds = [4, 8, 12, 16, 20]
        self.results = None

    def findHands(self, img, draw=True):
        # MediaPipe expects RGB format
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Convert to an mp.Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)
        
        # Detect hands in the image
        self.results = self.detector.detect(mp_image)

        if self.results.hand_landmarks and draw:
            for hand_landmarks in self.results.hand_landmarks:
                self.draw_landmarks(img, hand_landmarks)
        return img

    def draw_landmarks(self, img, landmarks, draw_joints=True, draw_lines=True):
        h, w, c = img.shape
        
        if draw_joints:
            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(img, (cx, cy), 3, (255, 0, 255), cv2.FILLED)
            
        if draw_lines:
            connections = [
                (0,1), (1,2), (2,3), (3,4),
                (0,5), (5,6), (6,7), (7,8),
                (5,9), (9,10), (10,11), (11,12),
                (9,13), (13,14), (14,15), (15,16),
                (13,17), (17,18), (18,19), (19,20),
                (0,17), (5,9), (9,13), (13,17) # palm bounding
            ]
            for connection in connections:
                p1, p2 = connection
                x1, y1 = int(landmarks[p1].x * w), int(landmarks[p1].y * h)
                x2, y2 = int(landmarks[p2].x * w), int(landmarks[p2].y * h)
                cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    def findPosition(self, img, handNo=0, draw=True):
        xList = []
        yList = []
        bbox = []
        self.lmList = []
        
        if self.results and self.results.hand_landmarks:
            if handNo < len(self.results.hand_landmarks):
                myHand = self.results.hand_landmarks[handNo]
                h, w, c = img.shape
                for id, lm in enumerate(myHand):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    xList.append(cx)
                    yList.append(cy)
                    self.lmList.append([id, cx, cy])
                    if draw:
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

                xmin, xmax = min(xList), max(xList)
                ymin, ymax = min(yList), max(yList)
                bbox = xmin, ymin, xmax, ymax

                if draw:
                    cv2.rectangle(img, (xmin - 20, ymin - 20), (xmax + 20, ymax + 20),
                                  (0, 255, 0), 2)

        return self.lmList, bbox

    def fingersUp(self):
        fingers = []
        if len(self.lmList) == 0:
            return fingers
            
        # Thumb
        if self.lmList[self.tipIds[0]][1] > self.lmList[self.tipIds[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # Fingers
        for id in range(1, 5):
            if self.lmList[self.tipIds[id]][2] < self.lmList[self.tipIds[id] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    def findDistance(self, p1, p2, img, draw=True, r=15, t=3):
        x1, y1 = self.lmList[p1][1:]
        x2, y2 = self.lmList[p2][1:]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), t)
            cv2.circle(img, (x1, y1), r, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), r, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (cx, cy), r, (0, 0, 255), cv2.FILLED)
            
        length = math.hypot(x2 - x1, y2 - y1)

        return length, img, [x1, y1, x2, y2, cx, cy]

def main():
    wCam, hCam = 640, 480
    frameR = 100 # Frame Reduction (Active Area)
    smoothening = 7

    pTime = 0
    plocX, plocY = 0, 0
    clocX, clocY = 0, 0
    
    scroll_plocY = 0 # Stores previous Y coordinate of hand explicitly for scrolling

    cap = cv2.VideoCapture(0)
    # Set webcam resolution
    cap.set(3, wCam)
    cap.set(4, hCam)
    
    # Initialize the detector
    detector = HandDetector(maxHands=1)
    
    try:
        wScr, hScr = pyautogui.size()
    except Exception as e:
        print(f"Error getting screen size: {e}")
        wScr, hScr = 1920, 1080 # Fallback
        
    pyautogui.FAILSAFE = False # Disable fail-safe measure if mouse reaches corner

    print("====================================")
    print("Welcome to Hand Gesture Mouse Control")
    print("------------------------------------")
    print("Gestures:")
    print("1. Move Mouse: Only Index Finger Up")
    print("2. Left Click: Index & Middle Fingers Up")
    print("3. Right Click: Index, Middle, & Ring Fingers Up")
    print("4. Scroll: Spider-man Gesture (Index & Pinky Up)")
    print("Press 'ESC' key to exit the program.")
    print("====================================")

    while True:
        # 1. Capture frame and find hands
        success, img = cap.read()
        if not success:
            print("Failed to access webcam.")
            break
            
        # Flip the image horizontally so it's intuitive (like a mirror)
        img = cv2.flip(img, 1)
        
        img = detector.findHands(img)
        lmList, bbox = detector.findPosition(img)

        # 2. Get the positions of tracking fingers
        if len(lmList) != 0:
            x1, y1 = lmList[8][1:]   # Index finger tip
            
            # 3. Check which fingers are up
            fingers = detector.fingersUp()
            
            # Draw the active movement boundary on the webcam feed
            cv2.rectangle(img, (frameR, frameR), (wCam - frameR, hCam - frameR),
                          (255, 0, 255), 2)

            # 4. Moving Mode: Only Index Finger is Up
            if fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 0 and fingers[4] == 0:
                # Map webcam coordinates to screen coordinates
                x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScr))
                y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScr))

                # Smoothen Values to avoid jitter
                clocX = plocX + (x3 - plocX) / smoothening
                clocY = plocY + (y3 - plocY) / smoothening

                # Move Mouse
                pyautogui.moveTo(clocX, clocY)
                cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
                plocX, plocY = clocX, clocY

            # 5. Left Clicking Mode: Only Index and middle fingers are up
            elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0:
                # Find distance between index & middle fingers
                length, img, lineInfo = detector.findDistance(8, 12, img)
                
                # Click mouse if distance is short
                if length < 40:
                    cv2.circle(img, (lineInfo[4], lineInfo[5]),
                               15, (0, 255, 0), cv2.FILLED)
                    pyautogui.click()
                    # Sleep slightly to prevent registering multiple rapid clicks
                    time.sleep(0.15)
                    
            # 6. Right Clicking Mode: Index, Middle, and Ring fingers are up
            elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 0:
                # Find distance between middle & ring fingers
                length, img, lineInfo = detector.findDistance(12, 16, img)
                
                # Right click if distance is short
                if length < 40:
                    cv2.circle(img, (lineInfo[4], lineInfo[5]),
                               15, (0, 0, 255), cv2.FILLED)
                    pyautogui.rightClick()
                    # Longer delay for right-clicks to avoid spamming the context menu
                    time.sleep(0.3)
                    
            # 7. Scrolling Mode: Spider-man Gesture (Index and Pinky Up, Middle and Ring Down)
            elif fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 0 and fingers[4] == 1:
                # Map coordinates for scrolling based on raw hand movement
                y_scroll = np.interp(y1, (frameR, hCam - frameR), (0, hScr))
                clocY_scroll = scroll_plocY + (y_scroll - scroll_plocY) / smoothening
                
                # Calculate movement delta 
                scroll_amount = int((scroll_plocY - clocY_scroll) * 0.75)
                
                if abs(scroll_amount) > 1: # Sensitivity threshold
                    pyautogui.scroll(scroll_amount)
                    cv2.circle(img, (x1, y1), 15, (0, 255, 255), cv2.FILLED)
                    
                scroll_plocY = clocY_scroll
            
            # If no active scroll mode, keep updating the scroll position 
            # to prevent jumpy scrolls once the gesture is enabled.
            else:
                y_scroll = np.interp(y1, (frameR, hCam - frameR), (0, hScr))
                scroll_plocY = y_scroll

        # Calculate and display Frame Rate (FPS)
        cTime = time.time()
        fps = 1 / (cTime - pTime) if pTime != 0 else 0
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (255, 0, 0), 3)

        # Display the processed image footprint
        cv2.imshow("Hand Gesture Mouse Control", img)
        
        # Check for ESC key press to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
