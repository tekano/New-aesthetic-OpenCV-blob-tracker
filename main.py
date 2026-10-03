import sys
import os
import cv2
import numpy as np
from yolo_tracker import YoloSegmenter
from visuals import VisualEngine
from tapir_tracker import TapirTracker
from eye_tracker_integration import EyeTrackerEngine
from face_tracker import FaceTracker
from ui_controls import UIControls

class NewAestheticTracker:
    def __init__(self):
        # 1. Initialize UI Controls
        print("Initializing UI Controls...")
        self.ui = UIControls("New Aesthetic Master")
        
        # 2. Initialize YOLO
        print("Initializing YOLO...")
        self.yolo = YoloSegmenter()
        
        # 3. Initialize TAPIR
        print("Initializing TAPIR...")
        self.tapir = TapirTracker()
        
        # 4. Initialize Face Tracker
        print("Initializing Face Tracker...")
        self.face_tracker = FaceTracker()
        
        # 5. Initialize Eye Tracker
        self.eye_tracker = EyeTrackerEngine(mode="real")
        
        # 6. Setup visual engine for "ethereal strings" and particles
        self.visuals = VisualEngine(max_trail_length=30)
        
    def detect_hands_yolo(self, frame, num_points):
        # Use YOLO to find points on segmented subjects (e.g., people/hands)
        return self.yolo.get_tracking_points(frame, num_points=num_points) # returns pts, mask, bboxes

    def track_pixels_tapir(self, frame, points_to_track):
        # Uses the TapirTracker module
        return self.tapir.track_pixels(frame, points_to_track)

    def run(self):
        cap = cv2.VideoCapture(0)
        # Downscale for performance and manageability
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Mirror the frame so it acts like a natural mirror (fixes left/right gaze inversion)
            frame = cv2.flip(frame, 1)
                
            # Get current UI settings
            settings = self.ui.get_state()
            theme = settings.get("theme", "Cyberpunk")
                
            # 1. YOLO segments the interesting parts (e.g., edges)
            current_points_count = len(self.tapir.tracked_points)
            if current_points_count < settings["num_points"]:
                points_to_add = settings["num_points"] - current_points_count
                new_tracking_points, seg_mask, bboxes = self.detect_hands_yolo(frame, points_to_add)
            else:
                new_tracking_points = []
                seg_mask = None
                bboxes = []
                # To still get bounding boxes when not actively seeking points, we could run YOLO again, 
                # but for performance let's just use what we have, or force it to run if show_bboxes is true.
                # Actually, YOLO is heavy. We will only get bboxes when we sample points.
                # Let's fix this: if they want bboxes or seg_mask, we MUST run YOLO.
                
            # Wait, if they have show_bboxes or segment_filter on, we MUST run YOLO every frame.
            if settings["show_bboxes"] or settings["show_segment_filter"]:
                # Force YOLO run without taking points if not needed
                points_to_add = max(0, settings["num_points"] - current_points_count)
                new_tracking_points, seg_mask, bboxes = self.detect_hands_yolo(frame, points_to_add)
            
            # Segment Filter: Dim the background heavily for high contrast HUD
            if settings["show_segment_filter"] and seg_mask is not None:
                # Dim by 80% to make the neon data pop
                frame = cv2.convertScaleAbs(frame, alpha=0.2, beta=0)
            
            # For debugging: If YOLO didn't find anything, spawn a point in the center to test visuals
            if not new_tracking_points and not self.tapir.tracked_points:
                h, w = frame.shape[:2]
                new_tracking_points = [(w//2, h//2)]
            
            # 2. TAPIR tracks those specific pixels through time
            tracked_points = self.track_pixels_tapir(frame, new_tracking_points)
            
            # 3. Face Tracker extracts orientation, draws aesthetics, and finds eye bounding boxes
            frame, eye_data, mouth_open, eyes_open, face_hud_data = self.face_tracker.process_frame(
                frame, 
                draw_face=settings["show_face"], 
                draw_mouth=settings["show_mouth"],
                draw_eyes=settings["show_eyes"],
                draw_depth=settings["show_depth"],
                theme_colors=theme
            )
            
            # 4. Eye Tracker gets gaze vectors from precise eye regions
            target_pt, left_eye, right_eye = self.eye_tracker.get_gaze(frame, eye_data, settings, eyes_open)
            
            # 5. Visual Layer (Glitz and Glitch)
            self.visuals.add_points_to_history(tracked_points)
            
            if settings["show_trails"]:
                frame = self.visuals.draw_ethereal_trails(frame, theme)
                
            if settings["show_particles"]:
                frame = self.visuals.emit_particles(frame, tracked_points, theme)
            else:
                self.visuals.particles.clear() # Clear them if turned off
                
            if settings["show_bboxes"] and bboxes:
                frame = self.visuals.draw_bounding_boxes(frame, bboxes, theme)
                
            if settings["show_face_hud"] and face_hud_data:
                frame = self.visuals.draw_face_hud(frame, face_hud_data, theme)
            
            # Dragon breath mode: Fire lasers ONLY if the feature is enabled, mouth open, and eyes open!
            if settings["show_lasers"] and target_pt and mouth_open and eyes_open:
                frame = self.visuals.draw_eye_lasers(frame, target_pt, left_eye, right_eye, theme)
                
            # 5. Debug Mode Overlay
            if settings["debug_segmask"]:
                # Colorize the mask and overlay it
                colored_mask = np.zeros_like(frame)
                colored_mask[:, :, 2] = seg_mask # Red mask
                frame = cv2.addWeighted(frame, 0.7, colored_mask, 0.5, 0)
                
            cv2.imshow("New Aesthetic Master", frame)
            
            # Key processing and Tkinter exit check
            if not settings["running"]:
                break
                
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            
            # cv2.getWindowProperty returns < 1 if the window is closed manually
            try:
                if cv2.getWindowProperty("New Aesthetic Master", cv2.WND_PROP_VISIBLE) < 1:
                    break
            except:
                pass
                
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = NewAestheticTracker()
    app.run()
