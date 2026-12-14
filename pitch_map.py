import cv2
import numpy as np


class PitchMap:
    """Calibration du premier plan de match.mp4, suivie à 640 px de large."""

    def __init__(self, image_points=None, pitch_points=None, image_size=(1920, 1080)):
        if (image_points is None) != (pitch_points is None):
            raise ValueError("Fournir quatre points correspondants dans chaque repère.")
        if image_points is None:
            image_points = [[1281, 517], [1277, 344], [599, 373], [106, 655]]
            pitch_points = [[52.5, 34], [52.5, 0], [16.5, 13.84], [16.5, 54.16]]
        image = np.float32(image_points) * (np.float32([640, 360]) / np.float32(image_size))
        pitch = np.float32(pitch_points)
        self.matrix = cv2.getPerspectiveTransform(image, pitch)
        self.key = None
        self.first = None
        self.filtered = {}
        self.grid = np.float32([[100,110],[540,110],[320,190],[100,285],[540,285]]).reshape(-1,1,2)

    def keyframe(self, gray, feet):
        mask = np.zeros_like(gray)
        mask[52:-16] = 255
        for x,y in feet.astype(int):
            cv2.rectangle(mask,(x-8,y-25),(x+8,y+4),0,-1)
        points = cv2.goodFeaturesToTrack(gray, 550, .006, 7, mask=mask)
        return gray, points, self.matrix.copy()

    def register(self, key, gray):
        source, points, matrix = key
        if points is None or len(points) < 16:
            return None
        options = dict(winSize=(21,21), maxLevel=3)
        dest, ok, _ = cv2.calcOpticalFlowPyrLK(source, gray, points, None, **options)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, source, dest, None, **options)
        keep = (ok.ravel()>0) & (reverse.ravel()>0) & (np.linalg.norm(back-points,axis=2).ravel()<1)
        if keep.sum() < 16:
            return None
        a,b = points[keep],dest[keep]
        warp, inliers = cv2.findHomography(b,a,cv2.RANSAC,1.3)
        if warp is None or inliers.sum() < max(16, .6*len(a)):
            return None
        support = b[inliers.ravel()>0]
        if cv2.contourArea(cv2.convexHull(support)) < 12000:
            return None
        candidate = matrix @ warp
        change = cv2.perspectiveTransform(self.grid,np.linalg.solve(self.matrix,candidate))
        if np.max(np.linalg.norm(change-self.grid,axis=2)) > 25:
            return None
        travel = np.median(np.linalg.norm((a-b)[inliers.ravel()>0],axis=2))
        return candidate, travel

    def draw(self, frame, output, feet, track_ids=None):
        gray = cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2GRAY)
        h, w = output.shape[:2]
        pts = np.float32(feet).reshape(-1,2) * np.float32([640/w,360/h])
        if self.key is None:
            self.first = self.key = self.keyframe(gray,pts)
            valid = True
        else:
            result = self.register(self.key,gray)
            if result is None and self.key is not self.first:
                result = self.register(self.first,gray)
            valid = result is not None
            if valid:
                self.matrix, travel = result
                if travel > 14:
                    self.key = self.keyframe(gray,pts)
        panel = np.full((145, 219, 3), (46, 90, 43), np.uint8)
        white = (205, 220, 205)
        cv2.rectangle(panel, (4, 4), (214, 140), white)
        cv2.line(panel, (109, 4), (109, 140), white)
        cv2.circle(panel, (109, 72), 18, white)
        for x in (4, 181):
            cv2.rectangle(panel, (x, 32), (x+33, 112), white)
        updated = {}
        if valid and len(pts):
            for i, point in enumerate(cv2.perspectiveTransform(pts[:,None], self.matrix)[:, 0]):
                if track_ids is not None:
                    tid = int(track_ids[i])
                    old = self.filtered.get(tid)
                    if old is not None and np.linalg.norm(point-old) < 3:
                        point = old + .40*(point-old)
                    updated[tid] = point
                x,y = point
                if 0 <= x <= 105 and 0 <= y <= 68:
                    cv2.circle(panel, (round(4+2*x), round(4+2*y)), 3, (20, 220, 255), -1)
        if not valid:
            cv2.putText(panel, 'Recalage...', (55, 80), 0, .45, white, 1)
        self.filtered = updated
        width = max(1, w // 6)
        tile = cv2.resize(panel, (width, max(1, round(width*145/219))))
        output[8:8+tile.shape[0], w-width-8:w-8] = tile
