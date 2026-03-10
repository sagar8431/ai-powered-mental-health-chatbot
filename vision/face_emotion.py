import cv2
from deepface import DeepFace

def detect_face_emotion():

    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()

    cap.release()

    if not ret:
        return None

    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        emotion = result[0]["dominant_emotion"]
        return emotion

    except:
        return "no face detected"
