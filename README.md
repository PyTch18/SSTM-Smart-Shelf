# SSTM Smart Shelf

The camera side of a smart shelf prototype. It watches a shelf through a webcam, runs a YOLO model on each frame, and records a clip whenever something is detected. The results can also be sent to a ThingsBoard dashboard.

## What's in `main_detector.py`

- Finds the cameras connected to the machine and lets you choose one.
- Runs the custom YOLO model (`detection_model.pt`) on the live feed and shows the boxes it draws.
- Starts recording to `output.mp4` as soon as something is detected. It stops 3 seconds after the last detection.
- Has helpers to run the model over a saved video frame by frame and count each class. In the code, the classes map to six Egyptian banknote values, from 5 to 200 EGP.
- Has a `send_to_thingsboard` function that posts the counts as telemetry. It's commented out at the end of `main()`. To use it, add your device token and server URL.

`gpu_testing.py` is a quick check that PyTorch can see your CUDA GPU.

## Models

- `detection_model.pt`: our trained model, used by default
- `yolov8n.pt`, `yolo11n.pt`: the stock Ultralytics models we started from

## Running it

You need Python 3.9 or newer and a webcam.

```
pip install ultralytics opencv-python requests
python main_detector.py
```

Enter the camera index when it asks (0 is usually the external webcam). Press `q` to quit.

## Other branches

- `Amr_02` adds `sensor_cam_recorder.py`. It simulates a shelf weight sensor and saves the camera footage from a few seconds before and after the weight changes.
- `Abdulrahman` and `yehia` are teammates' working branches.
