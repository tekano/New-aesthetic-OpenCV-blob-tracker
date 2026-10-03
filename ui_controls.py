import cv2
import tkinter as tk
from threading import Thread

class UIControls:
    def __init__(self, window_name="New Aesthetic Controls"):
        self.state = {
            "show_particles": False,
            "show_trails": False,
            "show_lasers": False,
            "show_arrows": True,
            "show_bboxes": True,
            "show_face_hud": True,
            "show_segment_filter": False,
            "theme": "Cyberpunk",
            "debug_segmask": False,
            "show_face": False,
            "show_mouth": False,
            "show_eyes": False, # Precise MediaPipe Eyes
            "show_depth": False, # Machine Vision Depth Map
            "num_points": 5,
            "running": True
        }
        
        # Start tkinter in a separate thread so it doesn't block OpenCV's loop
        self.thread = Thread(target=self._run_tk, args=(window_name,), daemon=True)
        self.thread.start()

    def _run_tk(self, title):
        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry("340x600")
        self.root.attributes('-topmost', True) # Keep controls on top
        
        tk.Label(self.root, text="Aesthetic Layers", font=("Segoe UI", 14, "bold")).pack(pady=5)
        
        # Color Theme Dropdown
        self.theme_var = tk.StringVar(value="Cyberpunk")
        themes = ["Cyberpunk", "Hot Neon", "Matrix", "Ice"]
        theme_menu = tk.OptionMenu(self.root, self.theme_var, *themes)
        theme_menu.config(font=("Segoe UI", 10))
        theme_menu.pack(pady=5)
        
        # Create checkboxes
        self._create_toggle("Show Particles", "show_particles")
        self._create_toggle("Show Ethereal Trails", "show_trails")
        self._create_toggle("Show Gaze Lasers", "show_lasers")
        self._create_toggle("Show Gaze Arrows", "show_arrows")
        self._create_toggle("Show Bounding Boxes", "show_bboxes")
        self._create_toggle("Show Face Analysis HUD", "show_face_hud")
        self._create_toggle("Isolate Segment (Dim BG)", "show_segment_filter")
        self._create_toggle("Draw Face Mesh", "show_face")
        self._create_toggle("Draw Mouth Mesh", "show_mouth")
        self._create_toggle("Draw Precise Eyes", "show_eyes")
        self._create_toggle("Draw Depth Map", "show_depth")
        self._create_toggle("Debug SegMask", "debug_segmask")
        
        # Create sliders
        tk.Label(self.root, text="Target Tracking Points", font=("Segoe UI", 10)).pack(pady=(5, 0))
        slider = tk.Scale(self.root, from_=1, to=200, orient=tk.HORIZONTAL, command=self._update_points)
        slider.set(self.state["num_points"])
        slider.pack(fill=tk.X, padx=20)
        
        tk.Label(self.root, text="Gaze X Sensitivity", font=("Segoe UI", 10)).pack(pady=(2, 0))
        self.gaze_x_scale = tk.Scale(self.root, from_=10, to=200, orient=tk.HORIZONTAL)
        self.gaze_x_scale.set(100)
        self.gaze_x_scale.pack(fill=tk.X, padx=20)
        
        tk.Label(self.root, text="Gaze Y Sensitivity", font=("Segoe UI", 10)).pack(pady=(2, 0))
        self.gaze_y_scale = tk.Scale(self.root, from_=10, to=200, orient=tk.HORIZONTAL)
        self.gaze_y_scale.set(150)
        self.gaze_y_scale.pack(fill=tk.X, padx=20)
        
        tk.Label(self.root, text="Camera Angle Offset (Y)", font=("Segoe UI", 10)).pack(pady=(2, 0))
        self.gaze_y_offset = tk.Scale(self.root, from_=-10, to=10, orient=tk.HORIZONTAL, resolution=0.1)
        self.gaze_y_offset.set(2.0)
        self.gaze_y_offset.pack(fill=tk.X, padx=20)
        
        tk.Label(self.root, text="Camera Angle Offset (X)", font=("Segoe UI", 10)).pack(pady=(2, 0))
        self.gaze_x_offset = tk.Scale(self.root, from_=-10, to=10, orient=tk.HORIZONTAL, resolution=0.1)
        self.gaze_x_offset.set(0.0)
        self.gaze_x_offset.pack(fill=tk.X, padx=20)
        
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()
        
    def _create_toggle(self, text, state_key):
        var = tk.BooleanVar(value=self.state[state_key])
        def on_change():
            self.state[state_key] = var.get()
        cb = tk.Checkbutton(self.root, text=text, variable=var, command=on_change, font=("Segoe UI", 11))
        cb.pack(anchor=tk.W, padx=30, pady=1)
        
    def _update_points(self, val):
        self.state["num_points"] = int(val)
        
    def _on_close(self):
        self.state["running"] = False
        self.root.destroy()
        
    def get_state(self):
        s = self.state.copy()
        # Fetch slider values safely if window is still alive
        try:
            s["theme"] = self.theme_var.get()
            s["gaze_x_scale"] = self.gaze_x_scale.get()
            s["gaze_y_scale"] = self.gaze_y_scale.get()
            s["gaze_y_offset"] = self.gaze_y_offset.get()
            s["gaze_x_offset"] = self.gaze_x_offset.get()
        except:
            s["gaze_x_scale"] = 100
            s["gaze_y_scale"] = 150
            s["gaze_y_offset"] = 2.0
            s["gaze_x_offset"] = 0.0
        return s

    def process_key(self, key):
        pass # Keyboard shortcuts disabled in favor of UI panel

    def draw_hud(self, frame):
        return frame # HUD removed in favor of UI panel
