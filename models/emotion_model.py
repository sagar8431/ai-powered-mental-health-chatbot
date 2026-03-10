from transformers import pipeline

# Load pretrained emotion model
emotion_classifier = pipeline(
    "text-classification",
    model="bhadresh-savani/distilbert-base-uncased-emotion"
)

def detect_emotion(text):

    result = emotion_classifier(text)

    emotion = result[0]['label']
    score = result[0]['score']

    return emotion