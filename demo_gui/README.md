# YOLOv8 Egyptian Pound Bill Real-time Detector

A real-time object detection application using YOLOv8 to detect Egyptian pound bills through your webcam. This application detects denominations: 5Egp, 10Egp, 20Egp, 50Egp, 100Egp, and 200Egp.

## Features

- **Real-time Detection**: Live webcam feed with instant detection
- **Color-coded Bounding Boxes**: Different colors for each denomination
- **Confidence Scores**: Shows detection confidence percentage
- **FPS Counter**: Real-time performance monitoring
- **Detection Counter**: Shows number of bills detected in current frame
- **Interactive Controls**: Pause, screenshot, and quit functionality
- **Automatic Compatibility**: Built-in fix for models trained with older Ultralytics versions

## Setup Instructions

### 1. Create Virtual Environment

Open a terminal/command prompt in the project directory and run:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies

With the virtual environment activated, install required packages:

```bash
pip install -r requirements.txt
```

This will install:
- `ultralytics` - YOLOv8 framework
- `opencv-python` - Computer vision and GUI
- `numpy` - Numerical operations

### 3. Verify Model File

Make sure your trained model file `best.pt` is in the project directory.

## Usage

### Running the Application

1. **Activate the virtual environment** (if not already activated):
   ```bash
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

2. **Run the detector**:
   ```bash
   python realtime_detector.py
   ```

3. The application will:
   - Load your trained YOLOv8 model
   - Open your default webcam
   - Start detecting Egyptian pound bills in real-time

### Keyboard Controls

| Key | Action |
|-----|--------|
| `q` | Quit the application |
| `s` | Save screenshot of current frame |
| `SPACE` | Pause/Resume detection |

## Display Information

The application window shows:

- **Live video feed** with detected bills
- **Bounding boxes** around detected bills (color-coded by denomination)
- **Labels** showing denomination and confidence score
- **FPS counter** in the top-left corner
- **Detection count** showing number of bills detected
- **Status indicator** showing LIVE or PAUSED

## Color Coding

Each denomination has a unique color:

- **5Egp** - Green
- **10Egp** - Blue
- **20Egp** - Orange
- **50Egp** - Yellow
- **100Egp** - Magenta
- **200Egp** - Red

## Troubleshooting

### Camera Not Opening

If you get a "Could not open webcam" error:
- Make sure your webcam is connected and not being used by another application
- Try changing the camera index in the code (0, 1, 2, etc.)
- Check if your webcam drivers are up to date

### Model Not Found

If you get a "Model not found" error:
- Verify that `best.pt` exists in the same directory as `realtime_detector.py`
- Check the file name is exactly `best.pt`

### Poor Performance

If the detection is slow:
- Close other applications using your camera
- Try reducing the camera resolution
- Make sure you're using a GPU if available (CUDA/MPS)

### Package Installation Issues

If you encounter installation errors:
```bash
# Update pip first
python -m pip install --upgrade pip

# Then retry installing requirements
pip install -r requirements.txt
```

## Technical Details

- **Framework**: YOLOv8 (Ultralytics)
- **GUI**: OpenCV (cv2.imshow) for optimal real-time performance
- **Input**: Webcam (default camera index 0)
- **Model**: Custom trained YOLOv8s on Egyptian pound bills dataset
- **Classes**: 6 denominations (5, 10, 20, 50, 100, 200 Egp)

## Compatibility Note

The application includes an automatic compatibility fix for models trained with older versions of Ultralytics. If you encounter any `pathlib._local` errors, the application handles this automatically. A fixed version of your model (`best_fixed.pt`) has also been created for reference.

## Project Structure

```
demo_yolo2/
├── venv/                      # Virtual environment (created during setup)
├── best.pt                    # Trained YOLOv8 model
├── realtime_detector.py       # Main application script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## System Requirements

- Python 3.8 or higher
- Webcam or camera device
- Windows/macOS/Linux operating system
- Minimum 4GB RAM (8GB recommended)
- Optional: GPU with CUDA support for better performance

## Credits

Built with:
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)

---

**Note**: Make sure your trained model (`best.pt`) is compatible with the class names specified in the application.

