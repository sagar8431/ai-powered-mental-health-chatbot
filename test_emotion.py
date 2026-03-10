from models.emotion_model import detect_emotion

text = input("Enter a sentence: ")

emotion, score = detect_emotion(text)

print("Emotion:", emotion)
print("Confidence:", score)