# Real-Time Object Detection & Tracking System

A high-performance object detection and tracking system using **YOLOv3-Tiny** that detects and tracks **80 different objects** in real-time.

## Features

✅ **Detects 80 COCO Objects** - person, car, dog, cat, bicycle, phone, book, laptop, cup, and 70+ more  
✅ **Real-Time Tracking** - Assigns unique IDs to objects across frames  
✅ **Movement Detection** - Tracks direction and speed of each object  
✅ **CPU/GPU Support** - Works on any modern computer  
✅ **Simple & Clean** - Easy to use and understand  

## Quick Start

### 1. Activate Virtual Environment
```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Run Detection
```powershell
python main.py
```

Press **ESC** to exit.

## Usage Examples

### Webcam (Default)
```powershell
python main.py
```

### From Video File
```powershell
python main.py --source video.mp4
```

### Adjust Detection Sensitivity
```powershell
python main.py --conf 0.3   # Detect more objects (sensitive)
python main.py --conf 0.7   # Detect only clear objects (specific)
```

### Optimize for Speed
```powershell
python main.py --size 600   # Smaller = faster processing
```

## Detectable Objects (80 COCO Classes)

**People & Animals**  
person, dog, cat, horse, cow, bird, elephant, zebra, bear, sheep, giraffe

**Vehicles**  
car, bus, truck, train, bicycle, motorcycle, airplane, boat

**Common Objects**  
phone, laptop, cup, bottle, chair, sofa, bed, table, book, clock, vase, scissors, and 50+ more

## Output Information

Each detected object displays:
- **ID:X** - Unique tracking ID
- **Class Name** - What the object is
- **Direction** - Movement direction (↑ up, ↓ down, ← left, → right)
- **Speed** - Pixels moved per frame

Example: `ID:1 person → (4.2)` means Person object 1 is moving right at 4.2 pixels/frame

## Files

- `main.py` - Main detection pipeline
- `object_tracker.py` - Object tracking
- `utils.py` - Visualization utilities
- `coco.names` - 80 object class names
- `yolov3-tiny.cfg` - Network architecture
- `yolov3-tiny.weights` - Pre-trained weights
- `requirements.txt` - Dependencies

## Performance

- Real-time on CPU (15+ FPS)
- Lightweight model (65 MB)
- Low latency

## Troubleshooting

**Objects not detected?**
- Lower confidence: `python main.py --conf 0.2`
- Check lighting and camera

**Too many false detections?**
- Raise confidence: `python main.py --conf 0.7`

**Slow performance?**
- Reduce frame size: `python main.py --size 600`

