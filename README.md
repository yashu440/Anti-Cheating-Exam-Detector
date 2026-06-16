# Anti-Cheating Exam Detector

A computer vision-based solution for monitoring online exams and detecting suspicious activities in real-time.

## About

I built this project to address the growing need for reliable online exam proctoring. Using OpenCV and computer vision techniques, this system monitors test-takers through their webcam and flags potential cheating behaviors automatically.

## Key Features

- **Face Detection**: Monitors for single or multiple faces in the frame
- **Attention Tracking**: Detects when the user is looking away from the screen
- **Eye Monitoring**: Confirms the user's eyes are visible and focused
- **Presence Detection**: Alerts when the user leaves the camera view
- **Mobile Phone Detection**: Optional YOLO-based phone detection
- **Risk Scoring**: Dynamic scoring system that increases with suspicious behavior
- **Evidence Collection**: Auto-captures screenshots and records video of the session

## How It Works

The system uses OpenCV's Haar Cascade classifiers for face and eye detection. When you run the program, it:

1. Opens your webcam feed
2. Continuously analyzes each frame for suspicious activities
3. Displays visual feedback with colored alerts
4. Maintains a risk score that adjusts based on behavior
5. Automatically saves screenshots when cheating is detected
6. Records the entire session to a video file

The risk score increases when suspicious behavior is detected and gradually decreases when the user behaves normally, preventing false positives.

## Installation

Clone the repository:
```bash
git clone https://github.com/yashu440/Anti-Cheating-Exam-Detector.git
cd Anti-Cheating-Exam-Detector
```

Install dependencies:
```bash
pip install -r requirements.txt
```

That's it! The basic version works with just OpenCV and NumPy.

### Optional: Mobile Phone Detection

If you want to enable phone detection, download the YOLOv4 weights file (~250MB):

- Download: [yolov4.weights](https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights)
- Place it in the project directory

The system works perfectly fine without this - you'll just miss the phone detection feature.

## Usage

Run the program:
```bash
python main.py
```

Once started, you'll see your webcam feed with detection overlays:

- **Green box around face** = Everything is normal
- **Red alerts** = Suspicious behavior detected
- **Risk level indicator** = Normal, Medium, High, or Critical

The system will automatically take screenshots when it detects cheating (up to 4 screenshots). Press **'q'** to stop monitoring.

## Output Files

- `output.mp4` - Complete video recording with all detection overlays
- `cheating_proof_YYYYMMDD_HHMMSS.jpg` - Timestamped screenshot evidence

## Technical Details

Built with:
- Python 3.x
- OpenCV for computer vision
- NumPy for numerical operations
- Haar Cascade classifiers for face/eye detection
- Optional: YOLOv4 for object detection

The code is optimized to run on standard hardware without requiring GPU acceleration.

## Contributing

Feel free to fork this project and submit pull requests. Some ideas for improvements:

- Add audio monitoring for suspicious sounds
- Implement gaze tracking for more accurate attention detection
- Create a web dashboard for proctors
- Add support for multiple concurrent examinees

## License

MIT License - see LICENSE file for details.

## Contact

**S Yaswanth**
- GitHub: [@yashu440](https://github.com/yashu440)
- Email: yaswanthsampathi@gmail.com

If you find this project useful, give it a star! ⭐
