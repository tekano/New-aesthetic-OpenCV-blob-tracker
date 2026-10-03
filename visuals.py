import cv2
import numpy as np
import random

class VisualEngine:
    def __init__(self, max_trail_length=60): # Increased history for longer, smoother trails!
        self.max_trail_length = max_trail_length
        self.point_history = []  # Stores a list of tracked points per frame
        self.particles = []      # For the emitter system
        
    def get_theme_colors(self, theme):
        if theme == "Cyberpunk":
            return {
                "trail": (255, 100, 255), # Pink
                "particle_range": [(200, 50, 200), (255, 100, 255), (0, 255, 255)],
                "laser_core": (255, 255, 255),
                "laser_glow": (255, 50, 255),
                "target": (0, 255, 255)
            }
        elif theme == "Hot Neon":
            return {
                "trail": (0, 165, 255), # Orange
                "particle_range": [(0, 0, 255), (0, 165, 255), (0, 255, 255)], # Red to Yellow
                "laser_core": (255, 255, 255),
                "laser_glow": (0, 165, 255),
                "target": (0, 0, 255)
            }
        elif theme == "Matrix":
            return {
                "trail": (0, 255, 0), # Green
                "particle_range": [(0, 150, 0), (0, 255, 0), (200, 255, 200)],
                "laser_core": (200, 255, 200),
                "laser_glow": (0, 255, 0),
                "target": (0, 255, 0)
            }
        elif theme == "Ice":
            return {
                "trail": (255, 255, 0), # Cyan
                "particle_range": [(255, 200, 0), (255, 255, 200), (255, 255, 255)],
                "laser_core": (255, 255, 255),
                "laser_glow": (255, 200, 0),
                "target": (255, 255, 255)
            }
        return self.get_theme_colors("Cyberpunk")

    def add_points_to_history(self, points):
        """Adds current TAPIR points to the trail history."""
        self.point_history.append(points)
        if len(self.point_history) > self.max_trail_length:
            self.point_history.pop(0)

    def draw_ethereal_trails(self, frame, theme="Cyberpunk"):
        """
        Draws fading motion trails mapping the historical movement of the tracked pixels.
        """
        overlay = frame.copy()
        colors = self.get_theme_colors(theme)
        base_color = colors["trail"]
        
        # We need at least 2 frames of history to draw a line
        if len(self.point_history) < 2:
            return frame
            
        for i in range(1, len(self.point_history)):
            alpha = i / len(self.point_history)
            
            # Fade the color
            color = (int(base_color[0] * alpha), int(base_color[1] * alpha), int(base_color[2] * alpha))
            thickness = int(3 * alpha) + 1
            
            prev_points = self.point_history[i-1] # Dict {id: (x,y)}
            curr_points = self.point_history[i]   # Dict {id: (x,y)}
            
            for pid, p2 in curr_points.items():
                if pid in prev_points:
                    p1 = prev_points[pid]
                    cv2.line(overlay, p1, p2, color, thickness, cv2.LINE_AA)
                
        # Blend the ethereal glow onto the frame
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        return frame

    def emit_particles(self, frame, points, theme="Cyberpunk"):
        """
        Generates particle stickers floating outwards from the center of the silhouette.
        """
        colors = self.get_theme_colors(theme)
        prange = colors["particle_range"]
        
        if not points:
            return frame
            
        pts = list(points.values())
        if len(pts) > 0:
            center_x = sum([p[0] for p in pts]) / len(pts)
            center_y = sum([p[1] for p in pts]) / len(pts)
            
            # Spawn new particles at current points
            for pt in pts:
                # Vector from center of silhouette to the edge point
                dx = pt[0] - center_x
                dy = pt[1] - center_y
                
                mag = max(1, np.sqrt(dx*dx + dy*dy))
                
                # Normalize and scale to give outward velocity
                vx = (dx / mag) * random.uniform(1, 4)
                vy = (dy / mag) * random.uniform(1, 4)
                
                # Pick a random color from the theme palette
                c1 = random.choice(prange)
                c2 = random.choice(prange)
                color = (
                    random.randint(min(c1[0], c2[0]), max(c1[0], c2[0])),
                    random.randint(min(c1[1], c2[1]), max(c1[1], c2[1])),
                    random.randint(min(c1[2], c2[2]), max(c1[2], c2[2]))
                )
                
                life = random.randint(10, 30)
                char = random.choice(['0', '1', 'X', 'A', '7', 'Z'])
                self.particles.append([list(pt), vx, vy, life, life, color, char])
            
        # Update and draw particles
        for p in self.particles[:]:
            p[0][0] += p[1] # x += dx
            p[0][1] += p[2] # y += dy
            p[3] -= 1       # life -= 1
            
            if p[3] <= 0:
                self.particles.remove(p)
                continue
                
            alpha = p[3] / p[4]
            size = 0.3 + (alpha * 0.4)
            if size > 0:
                cv2.putText(frame, p[6], (int(p[0][0]), int(p[0][1])), cv2.FONT_HERSHEY_SIMPLEX, size, p[5], 1, cv2.LINE_AA)
                
        return frame

    def draw_eye_lasers(self, frame, target_pt, left_eye, right_eye, theme="Cyberpunk"):
        """
        Blasts lasers out of both eyes that converge perfectly on the screen target.
        """
        if target_pt is None:
            return frame
            
        colors = self.get_theme_colors(theme)
            
        # Draw "Burn Hole" / Target Crosshair where they are looking
        cv2.circle(frame, target_pt, 15, colors["target"], 2, cv2.LINE_AA)
        cv2.circle(frame, target_pt, 5, colors["laser_core"], -1, cv2.LINE_AA)
        
        # Telemetry UI around Target Point
        tx, ty = target_pt
        z_depth = random.uniform(10.0, 99.9) # Mock depth data
        cv2.putText(frame, f"X:{tx} Y:{ty} Z:{z_depth:.1f}cm", (tx + 20, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors["laser_glow"], 1, cv2.LINE_AA)
        cv2.putText(frame, "TARGET LOCK // TRACKING", (tx + 20, ty + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors["laser_glow"], 1, cv2.LINE_AA)
        cv2.line(frame, (tx+18, ty+13), (tx+180, ty+13), colors["laser_glow"], 1)
        
        # Draw converging lasers for both eyes
        for eye in [left_eye, right_eye]:
            # Draw Laser Core
            cv2.line(frame, eye, target_pt, colors["laser_core"], 4, cv2.LINE_AA)
            
            # Draw Laser Glow
            overlay = frame.copy()
            cv2.line(overlay, eye, target_pt, colors["laser_glow"], 12, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
            
            # Draw Intense Digital Data Strings flying along the laser path
            for _ in range(25):
                t = random.uniform(0.05, 0.95)
                data_x = int(eye[0] + t * (target_pt[0] - eye[0]))
                data_y = int(eye[1] + t * (target_pt[1] - eye[1]))
                
                char = random.choice(['0', '1', 'X', 'A', '7', 'F'])
                cv2.putText(frame, char, (data_x + random.randint(-30, 30), data_y + random.randint(-30, 30)), 
                            cv2.FONT_HERSHEY_SIMPLEX, random.uniform(0.3, 0.6), colors["laser_glow"], 1)
                            
        return frame

    def draw_bounding_boxes(self, frame, boxes, theme="Cyberpunk"):
        """
        Draws precise data-vision bounding boxes with class names and confidence scores.
        """
        colors = self.get_theme_colors(theme)
        glow_color = colors["laser_glow"]
        
        for x1, y1, x2, y2, name, conf in boxes:
            # Draw corners instead of full box for cooler aesthetic
            l = 20 # line length
            t = 2 # thickness
            
            # Top Left
            cv2.line(frame, (x1, y1), (x1+l, y1), glow_color, t)
            cv2.line(frame, (x1, y1), (x1, y1+l), glow_color, t)
            # Top Right
            cv2.line(frame, (x2, y1), (x2-l, y1), glow_color, t)
            cv2.line(frame, (x2, y1), (x2, y1+l), glow_color, t)
            # Bottom Left
            cv2.line(frame, (x1, y2), (x1+l, y2), glow_color, t)
            cv2.line(frame, (x1, y2), (x1, y2-l), glow_color, t)
            # Bottom Right
            cv2.line(frame, (x2, y2), (x2-l, y2), glow_color, t)
            cv2.line(frame, (x2, y2), (x2, y2-l), glow_color, t)
            
            # Bounding box core
            cv2.rectangle(frame, (x1, y1), (x2, y2), glow_color, 1)
            
            # Label
            label = f"[{name.upper()}] CONF:{conf:.2f}"
            cv2.putText(frame, label, (x1, max(15, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors["laser_core"], 1, cv2.LINE_AA)
            
        return frame

    def draw_face_hud(self, frame, face_hud_data, theme="Cyberpunk"):
        """
        Draws an AI facial analysis box that tracks the face, printing readouts 
        for emotions, smiles, and machine status.
        """
        colors = self.get_theme_colors(theme)
        glow = colors["laser_glow"]
        
        for idx, face in enumerate(face_hud_data):
            cx, cy = face["center"]
            emotion = face["emotion"]
            
            # Draw connecting line to HUD panel from the cheek/temple anchor
            hx, hy = cx + 80, cy - 80
            cv2.line(frame, (cx, cy), (hx, hy), glow, 1, cv2.LINE_AA)
            cv2.line(frame, (hx, hy), (hx + 170, hy), glow, 1, cv2.LINE_AA)
            
            # Draw HUD Text Readouts
            cv2.putText(frame, f"ID: SUBJECT_{idx:03d}", (hx + 5, hy - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, glow, 1)
            cv2.putText(frame, f"STATUS: TRACKING", (hx + 5, hy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, glow, 1)
            
            # Highlight emotion if it's not neutral
            em_color = colors["laser_core"] if emotion != "NEUTRAL" else glow
            cv2.putText(frame, f"EMOTION: {emotion}", (hx + 5, hy + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, em_color, 1, cv2.LINE_AA)
            cv2.putText(frame, f"S-RATIO: {face['smile_ratio']:.3f}", (hx + 5, hy + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, glow, 1)
            
        return frame
