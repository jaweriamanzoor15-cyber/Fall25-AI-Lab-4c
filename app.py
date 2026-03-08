import cv2
import numpy as np

class VideoCamera:
    def __init__(self):
        self.video = cv2.VideoCapture(0)

    def __del__(self):
        self.video.release()

    def get_frame(self):
        ret, frame = self.video.read()
        if not ret:
            return None

        frame = cv2.flip(frame, 1)

        # Region of Interest (where hand should be)
        roi = frame[100:400, 100:400]
        cv2.rectangle(frame, (100,100), (400,400), (0,255,0), 2)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (35,35), 0)
        _, thresh = cv2.threshold(blur, 0, 255,
                                  cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(thresh.copy(),
                                       cv2.RETR_TREE,
                                       cv2.CHAIN_APPROX_NONE)

        if len(contours) > 0:
            cnt = max(contours, key=lambda x: cv2.contourArea(x))

            hull = cv2.convexHull(cnt)
            cv2.drawContours(roi, [cnt], -1, (0,255,0), 2)
            cv2.drawContours(roi, [hull], -1, (0,0,255), 2)

            hull = cv2.convexHull(cnt, returnPoints=False)
            defects = cv2.convexityDefects(cnt, hull)

            finger_count = 0

            if defects is not None:
                for i in range(defects.shape[0]):
                    s,e,f,d = defects[i,0]
                    start = tuple(cnt[s][0])
                    end = tuple(cnt[e][0])
                    far = tuple(cnt[f][0])

                    a = np.linalg.norm(np.array(start)-np.array(end))
                    b = np.linalg.norm(np.array(start)-np.array(far))
                    c = np.linalg.norm(np.array(end)-np.array(far))

                    angle = np.arccos((b**2 + c**2 - a**2)/(2*b*c))

                    if angle <= np.pi/2:
                        finger_count += 1
                        cv2.circle(roi, far, 5, [255,0,0], -1)

            cv2.putText(frame, f"Fingers: {finger_count+1}", (50,50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()