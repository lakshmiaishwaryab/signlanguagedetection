# Hand Gesture Recognition (Sign Language Detection)

Real-time hand gesture recognition from a webcam using **OpenCV**, **MediaPipe Hands** and a **scikit-learn Random Forest** classifier.

Recognises 5 gestures: **Thumbs Up, Hi, Victory, Punch, Talk**.

## How it works

1. **Collect images** – `collect_imgs.py` captures 100 webcam frames per gesture class into `./data/<class>/`.
2. **Extract features** – `create_dataset.py` runs MediaPipe Hands on each image, takes the 21 hand landmarks, normalises their (x, y) coordinates relative to the hand's bounding box, and saves the feature vectors to `data.pickle`.
3. **Train** – `train_classifier.py` trains a `RandomForestClassifier` on an 80/20 stratified split, prints test accuracy and saves the model to `model.p`.
4. **Live inference** – `inference_classifier.py` draws the detected hand landmarks on the live camera feed and labels the predicted gesture.

`camera_checking.py` is a small utility to confirm the webcam works.

## Tech stack

Python · OpenCV · MediaPipe · scikit-learn · NumPy

## Run it

```bash
pip install opencv-python mediapipe scikit-learn numpy matplotlib
python camera_checking.py      # optional: test the webcam (press q to quit)
python collect_imgs.py         # press q when ready for each class
python create_dataset.py
python train_classifier.py
python inference_classifier.py
```
