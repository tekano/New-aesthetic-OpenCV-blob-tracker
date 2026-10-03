import cv2
import numpy as np
try:
    from ultralytics import YOLO
except ImportError:
    print("Please install ultralytics: pip install ultralytics")
    YOLO = None

class YoloSegmenter:
    def __init__(self, model_path="yolov8n-seg.pt"):
        """
        Initializes the YOLO segmentation model.
        Defaults to the nano segmentation model for fast real-time performance.
        """
        if YOLO is not None:
            self.model = YOLO(model_path)
        else:
            self.model = None
            
    def get_tracking_points(self, frame, num_points=5, target_class=0):
        """
        Runs YOLO segmentation on the frame and returns randomly sampled points 
        from the generated masks to be passed to TAPIR.
        Also returns the combined mask for debugging and bounding boxes for data vision.
        """
        mask_overlay = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
        
        if self.model is None:
            return [], mask_overlay, []

        # Run inference (lower imgsz significantly speeds up processing)
        results = self.model.predict(frame, imgsz=320, verbose=False)
        sampled_points = []
        bboxes = []
        
        for result in results:
            if result.boxes is not None:
                # Extract Bounding Boxes
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    name = result.names[cls]
                    
                    # Scale coordinates if YOLO resized internally, but xyxy is usually original image scale
                    bboxes.append((int(x1), int(y1), int(x2), int(y2), name, conf))
                    
            if result.masks is not None:
                for mask, cls in zip(result.masks.data, result.boxes.cls):
                    if int(cls) == target_class:
                        mask_np = mask.cpu().numpy()
                        mask_resized = cv2.resize(mask_np, (frame.shape[1], frame.shape[0]))
                        
                        # Find the EDGES of the mask for the particles
                        mask_uint8 = (mask_resized * 255).astype(np.uint8)
                        edges = cv2.Canny(mask_uint8, 100, 200)
                        
                        # Add to the debug overlay (now shows edges instead of fill)
                        mask_overlay = cv2.bitwise_or(mask_overlay, edges)
                        
                        y_coords, x_coords = np.where(edges > 0)
                        if len(x_coords) > 0:
                            indices = np.random.choice(len(x_coords), min(num_points, len(x_coords)), replace=False)
                            for idx in indices:
                                sampled_points.append((int(x_coords[idx]), int(y_coords[idx])))
                                
        return sampled_points, mask_overlay, bboxes
