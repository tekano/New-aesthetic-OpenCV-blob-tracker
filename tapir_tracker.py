import numpy as np
import cv2

class TapirTracker:
    def __init__(self):
        print("Initializing Optical Flow Pixel Tracker (Fast TAPIR Alternative)...")
        self.tracked_points = {} # {id: (x, y)}
        self.next_id = 0
        self.prev_gray = None
        
        # Lucas-Kanade parameters
        self.lk_params = dict(winSize=(15, 15),
                              maxLevel=2,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    def track_pixels(self, frame, new_points):
        """
        Tracks pixels across frames using robust Optical Flow.
        Returns a dict of {id: (x, y)}
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # If we have no history, just initialize
        if self.prev_gray is None:
            self.prev_gray = gray
            if new_points:
                for pt in new_points:
                    self.tracked_points[self.next_id] = (float(pt[0]), float(pt[1]))
                    self.next_id += 1
            return {k: (int(v[0]), int(v[1])) for k, v in self.tracked_points.items()}
            
        ids = list(self.tracked_points.keys())
        current_pts_list = [self.tracked_points[i] for i in ids]
        
        # Add new points
        if new_points:
            for pt in new_points:
                ids.append(self.next_id)
                current_pts_list.append((float(pt[0]), float(pt[1])))
                self.next_id += 1
                
        if not current_pts_list:
            self.prev_gray = gray
            return {}
            
        current_pts = np.array(current_pts_list, dtype=np.float32).reshape(-1, 1, 2)
            
        # Calculate Optical Flow
        next_pts, status, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, current_pts, None, **self.lk_params)
        
        # Keep only the "good" points that successfully tracked
        new_tracked = {}
        if next_pts is not None:
            for i, (new, stat) in enumerate(zip(next_pts, status)):
                if stat == 1:
                    new_tracked[ids[i]] = (float(new[0][0]), float(new[0][1]))
                    
        # Cap the maximum number of tracked points to prevent severe lag
        MAX_POINTS = 50
        if len(new_tracked) > MAX_POINTS:
            # Sort by ID (keep newest)
            sorted_keys = sorted(list(new_tracked.keys()))[-MAX_POINTS:]
            new_tracked = {k: new_tracked[k] for k in sorted_keys}
                    
        # Update state
        self.tracked_points = new_tracked
        self.prev_gray = gray
        
        # Return as integer coordinates for drawing
        return {k: (int(v[0]), int(v[1])) for k, v in self.tracked_points.items()}
