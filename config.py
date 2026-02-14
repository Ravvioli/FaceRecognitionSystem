"""Configuration settings for face recognition."""

# Path to whitelist folder containing reference images
WHITELIST_FOLDER = "whitelist"

# DeepFace model for face recognition
# Options: VGG-Face, Facenet, Facenet512, OpenFace, DeepFace, DeepID, ArcFace, Dlib, SFace
MODEL_NAME = "VGG-Face"  # Good balance of speed and accuracy

# DeepFace detector backend
# Options: opencv, ssd, dlib, mtcnn, retinaface, mediapipe, yolov8, yunet, fastmtcnn
DETECTOR_BACKEND = "ssd"  # Fast and reliable

# Distance threshold for face matching (lower = stricter)
# For Facenet512 with cosine distance, typical threshold is 0.40
DISTANCE_THRESHOLD = 0.40

# Webcam settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
