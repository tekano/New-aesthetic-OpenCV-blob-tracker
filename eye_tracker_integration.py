import cv2
import numpy as np
import sys
import os

# Add EyeTracker to path to use their darkest area function
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'EyeTracker')))
try:
    import OrloskyPupilDetector as pupil_det
except ImportError:
    pupil_det = None

class EyeTrackerEngine:
    def __init__(self, mode="real"):
        self.mode = mode
        print(f"Initializing PRECISE EyeTracker Engine (MediaPipe Iris Driven)...")
        # Exponential Moving Average for smooth lasers
        self.gaze_ema = None
        self.alpha = 0.3 # Smoothing factor (lower = smoother)

    def get_gaze(self, frame, eye_data_list, settings, eyes_open=True):
        """
        Calculates a screen-space target point where both eyes converge,
        using calibration offsets from the UI.
        """
        if not eye_data_list:
            return None, None, None

        h, w = frame.shape[:2]
        eye_data = eye_data_list[0]
        
        lx, ly = eye_data["left_iris"]
        lsx, lsy = eye_data["left_socket"]
        rx, ry = eye_data["right_iris"]
        rsx, rsy = eye_data["right_socket"]
        
        # Calculate raw offset of iris from socket center
        ldx, ldy = lx - lsx, ly - lsy
        rdx, rdy = rx - rsx, ry - rsy
        
        # Average both eyes to get a single precise focal intent
        avg_dx = (ldx + rdx) / 2.0
        avg_dy = (ldy + rdy) / 2.0
        
        # Smooth the focal intent
        if self.gaze_ema is None:
            self.gaze_ema = [avg_dx, avg_dy]
        else:
            self.gaze_ema[0] = self.alpha * avg_dx + (1 - self.alpha) * self.gaze_ema[0]
            self.gaze_ema[1] = self.alpha * avg_dy + (1 - self.alpha) * self.gaze_ema[1]
            
        smooth_dx, smooth_dy = self.gaze_ema
        
        # Map physical offset to a 2D pixel on the screen!
        target_x = int((w / 2) + (smooth_dx - settings["gaze_x_offset"]) * settings["gaze_x_scale"])
        target_y = int((h / 2) + (smooth_dy - settings["gaze_y_offset"]) * settings["gaze_y_scale"])
        target_pt = (target_x, target_y)
        
        # Draw physical arrows pointing to the exact target point
        if settings.get("show_arrows", True) and eyes_open:
            def draw_arrow(ex, ey, tx, ty):
                dx = tx - ex
                dy = ty - ey
                mag = max(1, np.sqrt(dx*dx + dy*dy))
                length = min(30, mag) # Draw a short 30px arrow segment
                end_x = int(ex + (dx/mag)*length)
                end_y = int(ey + (dy/mag)*length)
                cv2.arrowedLine(frame, (int(ex), int(ey)), (end_x, end_y), (0, 255, 0), 2, tipLength=0.4)
            
            draw_arrow(lx, ly, target_x, target_y)
            draw_arrow(rx, ry, target_x, target_y)
        
        return target_pt, (lx, ly), (rx, ry)
