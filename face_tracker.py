import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    print("MediaPipe not installed. Please run: pip install mediapipe")
    mp = None

class FaceTracker:
    def __init__(self):
        if mp is not None:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                max_num_faces=1, 
                refine_landmarks=True, 
                min_detection_confidence=0.5, 
                min_tracking_confidence=0.5
            )
            self.mp_drawing = mp.solutions.drawing_utils
            # Cyberpunk styling for face meshes
            self.face_spec = self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=0)
            self.mouth_spec = self.mp_drawing.DrawingSpec(color=(255, 0, 255), thickness=1, circle_radius=0)
        else:
            self.face_mesh = None

    def get_eye_bounding_box(self, landmarks, eye_indices, w, h):
        """Helper to compute a bounding box for an eye region from landmarks."""
        x_coords = [landmarks[i].x * w for i in eye_indices]
        y_coords = [landmarks[i].y * h for i in eye_indices]
        
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        
        # Add padding to include the pupil comfortably
        pad_x = int((x_max - x_min) * 0.4)
        pad_y = int((y_max - y_min) * 0.8)
        
        return (max(0, x_min - pad_x), max(0, y_min - pad_y), 
                (x_max - x_min) + pad_x*2, (y_max - y_min) + pad_y*2)

    def process_frame(self, frame, draw_face=True, draw_mouth=True, draw_eyes=True, draw_depth=False, theme_colors=None):
        """
        Extracts face/mouth/eye outlines and calculates precise iris centers.
        Returns: modified_frame, eye_data_list, mouth_open (boolean), eyes_open (boolean), face_hud_data (list)
        """
        eye_data = []
        mouth_open = False
        eyes_open = True
        face_hud_data = []
        
        if self.face_mesh is None:
            return frame, eye_data, mouth_open, eyes_open, face_hud_data
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            h, w = frame.shape[:2]
            for face_landmarks in results.multi_face_landmarks:
                
                # Check for Mouth Open/Close (Dragon breath trigger)
                # Landmark 13 is inner top lip, 14 is inner bottom lip
                if len(face_landmarks.landmark) > 14:
                    upper_lip = face_landmarks.landmark[13]
                    lower_lip = face_landmarks.landmark[14]
                    lip_distance = (lower_lip.y - upper_lip.y) * h
                    
                    if lip_distance > 8.0: # 8 pixels of gap is a solid "open" state
                        mouth_open = True
                        
                # Check for Eyes Open/Closed (Blink trigger)
                # Left eye: 159 (top), 145 (bottom) | Right eye: 386 (top), 374 (bottom)
                if len(face_landmarks.landmark) > 386:
                    left_blink_dist = (face_landmarks.landmark[145].y - face_landmarks.landmark[159].y) * h
                    right_blink_dist = (face_landmarks.landmark[374].y - face_landmarks.landmark[386].y) * h
                    # If either eye's lid distance is very small, we consider it a blink
                    if left_blink_dist < 3.0 or right_blink_dist < 3.0:
                        eyes_open = False
                        
                    # Face Analysis HUD Data Calculation
                    # Jaw width (234 left, 454 right)
                    jaw_width = abs(face_landmarks.landmark[454].x - face_landmarks.landmark[234].x)
                    # Mouth width (61 left, 291 right)
                    mouth_width = abs(face_landmarks.landmark[291].x - face_landmarks.landmark[61].x)
                    
                    emotion = "NEUTRAL"
                    smile_ratio = mouth_width / jaw_width if jaw_width > 0 else 0
                    
                    if not eyes_open:
                        emotion = "BLINKING"
                    elif mouth_open:
                        emotion = "SURPRISED"
                    elif smile_ratio > 0.42:
                        emotion = "HAPPY"
                        
                    # HUD Anchor (Right cheek edge from camera perspective)
                    anchor = face_landmarks.landmark[454]
                    cx, cy = int(anchor.x * w), int(anchor.y * h)
                    
                    face_hud_data.append({
                        "center": (cx, cy),
                        "emotion": emotion,
                        "smile_ratio": smile_ratio
                    })
                
                # Z-Depth Machine Vision Overlay
                if draw_depth:
                    for connection in self.mp_face_mesh.FACEMESH_TESSELATION:
                        pt1 = face_landmarks.landmark[connection[0]]
                        pt2 = face_landmarks.landmark[connection[1]]
                        
                        # Depth (Z) usually ranges from roughly -0.05 (close/nose) to +0.05 (far/ears)
                        avg_z = (pt1.z + pt2.z) / 2.0
                        
                        # Normalize z to a 0.0 - 1.0 range
                        norm_z = max(0, min(1, (avg_z + 0.05) / 0.1))
                        
                        # Heatmap: Red is close (norm_z ~ 0), Blue is far (norm_z ~ 1)
                        r = int(255 * (1 - norm_z))
                        g = int(255 * (1 - abs(norm_z - 0.5) * 2)) # Green peaks in the middle
                        b = int(255 * norm_z)
                        
                        x1, y1 = int(pt1.x * w), int(pt1.y * h)
                        x2, y2 = int(pt2.x * w), int(pt2.y * h)
                        
                        cv2.line(frame, (x1, y1), (x2, y2), (b, g, r), 1, cv2.LINE_AA)
                
                # Aesthetic overlays
                if draw_face:
                    self.mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=self.mp_face_mesh.FACEMESH_FACE_OVAL,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.face_spec)
                        
                if draw_mouth:
                    self.mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=self.mp_face_mesh.FACEMESH_LIPS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mouth_spec)
                        
                if draw_eyes:
                    # Draw precise eyelids (handles blinking perfectly!)
                    self.mp_drawing.draw_landmarks(
                        image=frame, landmark_list=face_landmarks,
                        connections=self.mp_face_mesh.FACEMESH_LEFT_EYE,
                        landmark_drawing_spec=None, connection_drawing_spec=self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2))
                    self.mp_drawing.draw_landmarks(
                        image=frame, landmark_list=face_landmarks,
                        connections=self.mp_face_mesh.FACEMESH_RIGHT_EYE,
                        landmark_drawing_spec=None, connection_drawing_spec=self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2))
                    # Draw Iris
                    self.mp_drawing.draw_landmarks(
                        image=frame, landmark_list=face_landmarks,
                        connections=self.mp_face_mesh.FACEMESH_IRISES,
                        landmark_drawing_spec=None, connection_drawing_spec=self.mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=1))
                
                # Extract precise coordinates for the Eye Tracker (Gaze calculation)
                # Left Iris center is landmark 468, Right Iris center is 473
                if len(face_landmarks.landmark) > 473:
                    left_iris = face_landmarks.landmark[468]
                    right_iris = face_landmarks.landmark[473]
                    
                    # Left eye socket center (Average of outer 33 and inner 133)
                    left_socket_x = (face_landmarks.landmark[33].x + face_landmarks.landmark[133].x) / 2.0
                    left_socket_y = (face_landmarks.landmark[33].y + face_landmarks.landmark[133].y) / 2.0
                    
                    # Right eye socket center (Average of inner 362 and outer 263)
                    right_socket_x = (face_landmarks.landmark[362].x + face_landmarks.landmark[263].x) / 2.0
                    right_socket_y = (face_landmarks.landmark[362].y + face_landmarks.landmark[263].y) / 2.0
                    
                    eye_data.append({
                        "left_iris": (int(left_iris.x * w), int(left_iris.y * h)),
                        "left_socket": (int(left_socket_x * w), int(left_socket_y * h)),
                        "right_iris": (int(right_iris.x * w), int(right_iris.y * h)),
                        "right_socket": (int(right_socket_x * w), int(right_socket_y * h))
                    })
                        
        return frame, eye_data, mouth_open, eyes_open, face_hud_data
