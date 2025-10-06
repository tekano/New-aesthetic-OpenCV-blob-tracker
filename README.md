# New Aesthetic CV Blob Tracking Tool
### Live Video Blob Detection for Artists & Creatives

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/opencv-4.x-green.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**See Like a Cyborg** - A real-time blob detection and tracking tool designed for visual artists, VJ performers, and creative technologists. Transform your webcam feed into New Aesthetic  machine vision art with pulsing detection boxes, fading trails, and customizable aesthetics.

![Demo](demo.gif)
*Real-time blob tracking with ethereal visual effects*

---

## 🌟 Features

### Real-Time Detection
- **Live webcam processing** at 15-30+ FPS (depending on hardware)
- **Motion-based blob detection** using background subtraction
- **Color-based detection** with RGB threshold controls
- **Adjustable sensitivity** with real-time parameter tweaking

### Aesthetic Controls
- **Ethereal pulsing effects** - Detection boxes pulse and glow
- **Fading motion trails** - Track object movement with ghostly trails
- **Color-coded detections** - RGB color assignment for visual variety
- **Customizable appearance** - Line width, colors, opacity controls

### Professional Features
- **Real-time parameter adjustment** via trackbars (no restart needed)
- **Detection masks preview** - See what the algorithm detects
- **Background reset** - Adapt to changing lighting conditions
- **Frame export** - Save interesting moments

### Visual Modes
- **Beauty Pass** - Full detection with boxes and labels
- **Detection Masks** - Binary white-on-black masks
- **Confidence Maps** - Heat map visualization
- **Trails Mode** - Motion trails with fading effects

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11 (Python 3.8-3.11 supported)
- Webcam/camera device
- Windows/Mac/Linux

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/aesthetic-cv-blob-tracker.git
cd aesthetic-cv-blob-tracker
```

2. **Create virtual environment**
```bash
python -m venv blob-env
```

3. **Activate environment**
```bash
# Windows
blob-env\Scripts\activate

# Mac/Linux
source blob-env/bin/activate
```

4. **Install dependencies**
```bash
pip install -r requirements.txt
```

5. **Run the tracker**
```bash
python blob_tracker5.py
```

---

## 🎮 Usage

### Basic Controls

**Keyboard Shortcuts:**
- `q` - Quit application
- `r` - Reset background model (adapt to new lighting)
- `c` - Clear all trails
- `s` - Save current frame

**Trackbar Controls:**
The application opens two windows:
- **Main Window** - Live detection view
- **Controls Window** - Adjustable parameters

### Parameter Tweaking

**Detection Settings:**
- **Min Area** (500-5000) - Minimum blob size to detect
- **Max Area** (500-50000) - Maximum blob size
- **Threshold** (0-255) - Detection sensitivity
- **Blur Kernel** (1-15) - Noise reduction

**Visual Settings:**
- **Dilate/Erode** - Clean up detection masks
- **Track Length** (5-100) - Length of motion trails
- **Show Trails** (0/1) - Toggle trail visibility
- **Show Boxes** (0/1) - Toggle bounding boxes
- **Show Contours** (0/1) - Toggle contour outlines

### Detection Modes

Toggle between modes using the trackbars:
- **Motion Detection** (default) - Detects moving objects
- **Color Detection** - Detects specific RGB colors
  - Adjust Target R/G/B values (0-255)
  - Set Color Tolerance for matching range

---

## 🎨 Creative Applications

- **VJ Performances** - Live visual effects for music events
- **Interactive Installations** - Audience-responsive art
- **Motion Capture** - Quick movement analysis
- **Video Art** - Experimental film aesthetics
- **Live Streaming** - Unique visual overlays
- **Performance Art** - Body movement tracking

---

## 📦 Standalone Executable (Windows)

To create a standalone .exe that doesn't require Python:

1. **Install PyInstaller**
```bash
pip install pyinstaller
```

2. **Create executable**
```bash
pyinstaller --onefile --windowed --name "BlobTracker" blob_tracker5.py
```

3. **Find your .exe**
```
dist/BlobTracker.exe
```

The executable will be ~500MB and includes all dependencies. Share it with anyone!

---

## 🛠️ Technical Details

### Algorithm
- **Background Subtraction**: MOG2 (Mixture of Gaussians)
- **Blob Detection**: Contour detection with area filtering
- **Color Tracking**: RGB Euclidean distance matching
- **Trail System**: Position history with alpha blending

### Performance
- **CPU**: Intel i5 or better recommended
- **GPU**: Optional (OpenCV can use GPU acceleration)
- **RAM**: 4GB minimum, 8GB recommended
- **Camera**: Any webcam, higher FPS = better tracking

### Dependencies
- **OpenCV** (cv2) - Computer vision processing
- **NumPy** - Array operations
- **Python 3.11** - Core runtime

---

## 🎯 Tips & Tricks

### Best Results
- **Good lighting** - Consistent, even lighting works best
- **Static camera** - Mount camera for stable background
- **Contrast** - High contrast between objects and background
- **Distance** - 1-3 meters from camera optimal

### Troubleshooting

**Low FPS:**
- Reduce `Min Area` to detect fewer blobs
- Increase `Blur Kernel` to reduce processing
- Lower camera resolution in code

**Too Many Detections:**
- Increase `Min Area` threshold
- Increase `Threshold` value
- Use `Dilate/Erode` to clean up noise

**Not Detecting:**
- Press `r` to reset background
- Decrease `Threshold` value
- Check camera is working (test in other apps)
- Ensure good lighting

---

## 🔮 Future Features

Planned for future releases:
- Video file input (not just live webcam)
- PyQt interface with better controls
- Preset saving/loading
- Multiple camera support
- Recording functionality
- Advanced particle effects

---

## 🤝 Contributing

Contributions welcome! This tool was built for artists by artists. 

**Ideas for contributions:**
- New visual effects
- Performance optimizations
- Additional detection modes
- Better UI/UX
- Documentation improvements

---

## 📜 License

MIT License - Free for personal and commercial use.

---

## 🙏 Credits

Created with collaboration between human creativity and AI assistance(Claude 4)

**Inspired by:**
- TouchDesigner blob tracking visuals and plugins
- Massive Attack concert visuals trending
- New Aesthetic machine vision art
- The democratization of Computer Vision coding with creative AI tools

---

## 📞 Support

**Issues?** Open a GitHub issue
**Questions?** Check the Discussions tab
**Ideas?** We'd love to hear them!

---

## ⭐ Star This Project

If this tool helps your creative work, give it a star! It helps others discover it.

**#MachineVision #CreativeCoding #LiveVideo #BlobTracking #ArtTools**

---

*Built for the artists who refuse to learn TouchDesigner* 😎🤖✨
