import cv2
import numpy as np
from collections import defaultdict
import time

class BlobTracker:
    def __init__(self):
        # Initialize video capture
        self.cap = cv2.VideoCapture(0)  # 0 for default webcam
        
        # Set camera resolution to maximum for your Brio
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        
        # Background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=True
        )
        
        # Blob tracking parameters (adjustable via trackbars)
        self.min_area = 500
        self.max_area = 50000
        self.blur_kernel = 5
        self.threshold_value = 127
        self.dilate_iterations = 2
        self.erode_iterations = 1
        
        # Visual toggles
        self.show_trails = 0  # 0 = off, 1 = on
        self.show_boxes = 1   # 0 = off, 1 = on
        self.show_contours = 1  # 0 = off, 1 = on
        self.color_mode = 0   # 0 = motion detection, 1 = color detection
        
        # Color detection parameters - RGB based
        self.target_r = 255      # Red component (0-255)
        self.target_g = 0        # Green component (0-255)  
        self.target_b = 0        # Blue component (0-255)
        self.color_tolerance = 50 # How much RGB variation to allow
        
        # Tracking data
        self.blob_tracks = defaultdict(list)
        self.next_blob_id = 0
        self.max_track_length = 30
        
        # Colors for smooth cycling (ethereal whites and grays)
        self.colors = [
            (255, 255, 255),  # Pure white
            (220, 220, 255),  # Slight blue tint
            (255, 220, 220),  # Slight red tint
            (220, 255, 220),  # Slight green tint
            (240, 240, 240),  # Light gray
            (255, 255, 220),  # Slight yellow tint
            (255, 220, 255),  # Slight magenta tint
            (220, 255, 255),  # Slight cyan tint
        ]
        self.color_cycle_speed = 0.2  # Faster cycling for more dynamic feel
        
        self.setup_trackbars()
    
    def setup_trackbars(self):
        """Create trackbars for real-time parameter adjustment"""
        cv2.namedWindow('Controls', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Controls', 500, 400)  # Bigger for readability
        
        cv2.createTrackbar('Min Area', 'Controls', self.min_area, 5000, self.update_min_area)
        cv2.createTrackbar('Max Area', 'Controls', self.max_area, 100000, self.update_max_area)
        cv2.createTrackbar('Blur Kernel', 'Controls', self.blur_kernel, 15, self.update_blur)
        cv2.createTrackbar('Threshold', 'Controls', self.threshold_value, 255, self.update_threshold)
        cv2.createTrackbar('Dilate Iter', 'Controls', self.dilate_iterations, 10, self.update_dilate)
        cv2.createTrackbar('Erode Iter', 'Controls', self.erode_iterations, 10, self.update_erode)
        cv2.createTrackbar('Track Length', 'Controls', self.max_track_length, 100, self.update_track_length)
        
        # Visual toggles
        cv2.createTrackbar('Show Trails', 'Controls', self.show_trails, 1, self.update_show_trails)
        cv2.createTrackbar('Show Boxes', 'Controls', self.show_boxes, 1, self.update_show_boxes)
        cv2.createTrackbar('Show Contours', 'Controls', self.show_contours, 1, self.update_show_contours)
        cv2.createTrackbar('Color Mode', 'Controls', self.color_mode, 1, self.update_color_mode)
        
        # Color detection controls
        cv2.createTrackbar('Target R', 'Controls', self.target_r, 255, self.update_target_r)
        cv2.createTrackbar('Target G', 'Controls', self.target_g, 255, self.update_target_g)
        cv2.createTrackbar('Target B', 'Controls', self.target_b, 255, self.update_target_b)
        cv2.createTrackbar('Color Tolerance', 'Controls', self.color_tolerance, 100, self.update_color_tolerance)
    
    def update_min_area(self, val):
        self.min_area = max(val, 1)
    
    def update_max_area(self, val):
        self.max_area = max(val, self.min_area + 100)
    
    def update_blur(self, val):
        self.blur_kernel = max(val, 1) | 1  # Ensure odd number
    
    def update_threshold(self, val):
        self.threshold_value = val
    
    def update_dilate(self, val):
        self.dilate_iterations = val
    
    def update_erode(self, val):
        self.erode_iterations = val
    
    def update_track_length(self, val):
        self.max_track_length = max(val, 5)
    
    def update_show_trails(self, val):
        self.show_trails = val
    
    def update_show_boxes(self, val):
        self.show_boxes = val
    
    def update_show_contours(self, val):
        self.show_contours = val
    
    def update_color_mode(self, val):
        self.color_mode = val
    
    def update_target_r(self, val):
        self.target_r = val
    
    def update_target_g(self, val):
        self.target_g = val
    
    def update_target_b(self, val):
        self.target_b = val
    
    def update_color_tolerance(self, val):
        self.color_tolerance = val
    
    def detect_blobs(self, frame):
        """Detect blobs using either motion or color detection"""
        if self.color_mode == 1:
            return self.detect_color_blobs(frame)
        else:
            return self.detect_motion_blobs(frame)
    
    def detect_motion_blobs(self, frame):
        """Original motion-based blob detection"""
        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Remove shadows (they appear as gray in MOG2)
        fg_mask[fg_mask == 127] = 0
        
        # Blur to reduce noise
        if self.blur_kernel > 1:
            fg_mask = cv2.GaussianBlur(fg_mask, (self.blur_kernel, self.blur_kernel), 0)
        
        # Apply threshold
        _, thresh = cv2.threshold(fg_mask, self.threshold_value, 255, cv2.THRESH_BINARY)
        
        # Morphological operations to clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        if self.erode_iterations > 0:
            thresh = cv2.erode(thresh, kernel, iterations=self.erode_iterations)
        if self.dilate_iterations > 0:
            thresh = cv2.dilate(thresh, kernel, iterations=self.dilate_iterations)
        
        return self.extract_blobs_from_mask(thresh, frame)
    
    def detect_color_blobs(self, frame):
        """RGB-based color blob detection"""
        # Create mask based on RGB distance from target color
        target_color = np.array([self.target_b, self.target_g, self.target_r])  # OpenCV uses BGR
        
        # Calculate color distance for each pixel
        color_diff = np.abs(frame.astype(np.float32) - target_color)
        color_distance = np.sqrt(np.sum(color_diff**2, axis=2))
        
        # Create binary mask where colors are within tolerance
        color_mask = (color_distance <= self.color_tolerance * 1.73).astype(np.uint8) * 255  # 1.73 ≈ sqrt(3) for RGB space
        
        # Apply morphological operations to clean up
        kernel = np.ones((3, 3), np.uint8)
        if self.erode_iterations > 0:
            color_mask = cv2.erode(color_mask, kernel, iterations=self.erode_iterations)
        if self.dilate_iterations > 0:
            color_mask = cv2.dilate(color_mask, kernel, iterations=self.dilate_iterations)
        
        return self.extract_blobs_from_mask(color_mask, frame)
    
    def extract_blobs_from_mask(self, mask, original_frame):
        """Extract blob data from a binary mask"""
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area and extract blob data
        blobs = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_area <= area <= self.max_area:
                # Calculate blob center and bounding box
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Get average RGB color of the blob
                    mask_single = np.zeros(original_frame.shape[:2], dtype=np.uint8)
                    cv2.drawContours(mask_single, [contour], -1, 255, -1)
                    mean_color = cv2.mean(original_frame, mask=mask_single)[:3]  # BGR
                    rgb_color = (int(mean_color[2]), int(mean_color[1]), int(mean_color[0]))  # Convert to RGB
                    
                    blobs.append({
                        'center': (cx, cy),
                        'bbox': (x, y, w, h),
                        'area': area,
                        'contour': contour,
                        'rgb_color': rgb_color
                    })
        
        return blobs, mask
    
    def draw_blob_info(self, frame, blob, color, blob_id, frame_count):
        """Draw ethereal blob visualization elements"""
        cx, cy = blob['center']
        x, y, w, h = blob['bbox']
        area = blob['area']
        
        # Calculate ethereal effects
        time_factor = (frame_count * 0.1) % (2 * np.pi)
        pulse = (np.sin(time_factor + blob_id * 0.5) + 1) / 2  # 0 to 1 pulsing
        glow_alpha = 0.3 + 0.4 * pulse  # Pulsing transparency
        
        # White ethereal color with pulsing alpha
        white_color = (255, 255, 255)
        
        # Draw bounding box (only if enabled) with pulsing thickness
        if self.show_boxes:
            thickness = max(1, int(2 + pulse * 2))  # Pulsing thickness 1-4
            
            # First draw the semi-transparent colored fill
            if 'rgb_color' in blob:
                r, g, b = blob['rgb_color']
                fill_color = (b, g, r)  # OpenCV uses BGR
                alpha = 0.3 * glow_alpha  # Use pulsing alpha for dynamic effect
            else:
                # Default white semi-transparent fill for motion blobs
                fill_color = white_color
                alpha = 0.2 * glow_alpha  # Lighter fill for motion blobs
            
            # Create the filled rectangle with transparency
            overlay = np.zeros_like(frame, dtype=np.uint8)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), fill_color, -1)
            
            # Apply the overlay to the frame
            frame_roi = frame[y:y+h, x:x+w]
            overlay_roi = overlay[y:y+h, x:x+w]
            blended = cv2.addWeighted(frame_roi, 1-alpha, overlay_roi, alpha, 0)
            frame[y:y+h, x:x+w] = blended
            
            # Then draw the box outline in white on top
            cv2.rectangle(frame, (x, y), (x + w, y + h), white_color, thickness)
            
            # Create ethereal info text with colored RGB values
            if 'rgb_color' in blob:
                r, g, b = blob['rgb_color']
                
                # Draw ID and Area in white
                id_text = f"ID{blob_id}"
                area_text = f"Area{int(area)}"
                
                text_y_offset = int(-20 - pulse * 5)  # Floating text effect
                
                # Draw ID in white
                cv2.putText(frame, id_text, (x + 5, y + text_y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, white_color, 1)
                
                # Draw R value in RED
                r_text = f"R{r}"
                cv2.putText(frame, r_text, (x + 60, y + text_y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)  # Red color
                
                # Draw G value in GREEN  
                g_text = f"G{g}"
                cv2.putText(frame, g_text, (x + 100, y + text_y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)  # Green color
                
                # Draw B value in BLUE
                b_text = f"B{b}"
                cv2.putText(frame, b_text, (x + 140, y + text_y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)  # Blue color
                
                # Draw area in white below
                cv2.putText(frame, area_text, (x + 5, y + text_y_offset + 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, white_color, 1)
            else:
                # Motion mode - just show person label
                info_text = f"Person{blob_id + 1} Area{int(area)}"
                text_y_offset = int(-20 - pulse * 5)
                cv2.putText(frame, info_text, (x + 5, y + text_y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, white_color, 1)
        
        # Pulsing center point with glow effect
        center_size = int(4 + pulse * 6)  # Pulsing size 4-10
        cv2.circle(frame, (cx, cy), center_size, white_color, -1)
        # Add outer glow ring
        cv2.circle(frame, (cx, cy), center_size + 3, white_color, 1)
        
        # Draw ethereal contour outline (only if enabled)
        if self.show_contours:
            thickness = max(1, int(1 + pulse * 2))  # Pulsing contour
            cv2.drawContours(frame, [blob['contour']], -1, white_color, thickness)
    
    def get_smooth_color(self, blob_id, frame_count):
        """Get smoothly cycling color for blob"""
        # Create smooth color transitions
        base_color_index = blob_id % len(self.colors)
        
        # Add time-based cycling for smooth transitions
        time_offset = frame_count * self.color_cycle_speed
        color_float = (base_color_index + time_offset) % len(self.colors)
        
        # Interpolate between two colors for smooth transitions
        color1_idx = int(color_float) % len(self.colors)
        color2_idx = (color1_idx + 1) % len(self.colors)
        blend = color_float - int(color_float)
        
        color1 = self.colors[color1_idx]
        color2 = self.colors[color2_idx]
        
        # Blend the colors
        blended_color = tuple(
            int(color1[i] * (1 - blend) + color2[i] * blend) 
            for i in range(3)
        )
        
        return blended_color
    def draw_connections(self, frame, blobs):
        """Draw connections between nearby blobs"""
        if len(blobs) < 2:
            return
        
        for i, blob1 in enumerate(blobs):
            for j, blob2 in enumerate(blobs[i + 1:], i + 1):
                cx1, cy1 = blob1['center']
                cx2, cy2 = blob2['center']
                
                # Calculate distance between blobs
                distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
                
                # Draw connection if blobs are close enough
                max_connection_distance = 200
                if distance < max_connection_distance:
                    # Make line thicker for closer blobs
                    thickness = max(1, int(5 - (distance / max_connection_distance) * 4))
                    cv2.line(frame, (cx1, cy1), (cx2, cy2), (255, 255, 255), thickness)
    
    def draw_simple_trails(self, frame, frame_count):
        """Draw ethereal, fading movement trails"""
        if not self.show_trails:
            return
            
        for blob_id, positions in self.blob_tracks.items():
            if len(positions) > 2:  # Need at least 3 points for a meaningful trail
                
                # Check if there's actual movement
                total_movement = 0
                for i in range(1, len(positions)):
                    x1, y1 = positions[i-1]
                    x2, y2 = positions[i]
                    movement = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                    total_movement += movement
                
                # Only draw if there's meaningful movement
                if total_movement > 10:
                    # Ethereal white trails with heavy fading
                    white_color = (255, 255, 255)
                    
                    # Draw ghostly lines between consecutive points
                    for i in range(1, len(positions)):
                        # Heavy fade for older segments - more ethereal
                        age_factor = i / len(positions)  # 0 to 1
                        alpha = age_factor * 0.4  # Max 40% opacity - very ethereal
                        
                        # Apply heavy alpha to color for ghost effect
                        faded_color = tuple(int(c * alpha) for c in white_color)
                        thickness = 1  # Always thin for ethereal effect
                        
                        cv2.line(frame, positions[i-1], positions[i], faded_color, thickness)
    
    def update_tracking(self, blobs):
        """Simple blob tracking with movement filtering"""
        # Clear old tracks that haven't been updated
        active_tracks = {}
        
        for i, blob in enumerate(blobs):
            blob_id = i  # Simple ID assignment
            center = blob['center']
            
            # Only add to track if it's actually moving
            if blob_id in self.blob_tracks and len(self.blob_tracks[blob_id]) > 0:
                last_pos = self.blob_tracks[blob_id][-1]
                distance = np.sqrt((center[0] - last_pos[0])**2 + (center[1] - last_pos[1])**2)
                
                # Only update track if there's significant movement
                if distance > 3:  # Minimum movement threshold
                    active_tracks[blob_id] = self.blob_tracks[blob_id] + [center]
                else:
                    # Keep existing track but don't add new position
                    active_tracks[blob_id] = self.blob_tracks[blob_id]
            else:
                # New blob - start tracking
                active_tracks[blob_id] = [center]
            
            # Limit track length
            if len(active_tracks[blob_id]) > self.max_track_length:
                active_tracks[blob_id] = active_tracks[blob_id][-self.max_track_length:]
        
        # Update tracks and clean up old ones
        self.blob_tracks = active_tracks
    
    def run(self):
        """Main tracking loop"""
        print("Blob Tracker Started!")
        print("Controls:")
        print("- Press 'q' to quit")
        print("- Press 'r' to reset background model")
        print("- Press 'c' to clear all trails")
        print("- Press 's' to save current frame")
        print("- Use trackbars in 'Controls' window to adjust parameters")
        print("- Toggle 'Color Mode' to switch between motion and color detection")
        print("- In color mode, use R/G/B sliders to select target color (255,0,0 = pure red)")
        print("- Adjust 'Color Tolerance' for how close colors need to match")
        print("- Toggle 'Show Trails', 'Show Boxes', 'Show Contours' to debug visuals")
        
        # Create windows with specific properties
        cv2.namedWindow('Blob Tracker', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Processed Mask', cv2.WINDOW_NORMAL)
        
        # Set initial window sizes for higher resolution
        cv2.resizeWindow('Blob Tracker', 1280, 720)  # Larger main window
        cv2.resizeWindow('Processed Mask', 640, 360)  # Larger mask window
        
        # Position windows so they don't overlap
        cv2.moveWindow('Blob Tracker', 50, 50)
        cv2.moveWindow('Processed Mask', 1350, 50)
        cv2.moveWindow('Controls', 1350, 450)  # Lower position for bigger controls
        
        frame_count = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Detect blobs
            blobs, processed_mask = self.detect_blobs(frame)
            
            # Update tracking
            self.update_tracking(blobs)
            
            # Draw visualizations (only if enabled)
            if self.show_trails:
                self.draw_simple_trails(frame, frame_count)
            
            # Draw blob information with ethereal white styling
            for i, blob in enumerate(blobs):
                self.draw_blob_info(frame, blob, (255, 255, 255), i, frame_count)
            
            # Add frame info
            mode_text = "COLOR MODE" if self.color_mode else "MOTION MODE"
            if self.color_mode:
                target_color_text = f"R:{self.target_r} G:{self.target_g} B:{self.target_b}"
                info_text = f"Blobs: {len(blobs)} | Frame: {frame_count} | {mode_text} ({target_color_text})"
            else:
                info_text = f"Blobs: {len(blobs)} | Frame: {frame_count} | {mode_text}"
            
            cv2.putText(frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show frames
            cv2.imshow('Blob Tracker', frame)
            cv2.imshow('Processed Mask', processed_mask)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                # Reset background model
                self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                    history=500, varThreshold=50, detectShadows=True
                )
                print("Background model reset!")
            elif key == ord('c'):
                # Clear all trails
                self.blob_tracks.clear()
                print("Trails cleared!")
            elif key == ord('s'):
                # Save current frame
                filename = f"blob_frame_{frame_count}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Frame saved as {filename}")
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    tracker = BlobTracker()
    tracker.run()
