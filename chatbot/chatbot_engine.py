from models.emotion_model import detect_emotion
from memory.memory_store import save_chat

def generate_response(user_text):

    emotion = detect_emotion(user_text)

    save_chat(user_text, emotion)

    if emotion == "sadness":
        response = "I'm really sorry you're feeling this way. Do you want to talk about what's bothering you?"

    elif emotion == "anger":
        response = "It sounds like something frustrating happened. I'm here to listen."

    elif emotion == "fear":
        response = "That sounds worrying. You're not alone."

    elif emotion == "joy":
        response = "That's great to hear! I'm glad you're feeling happy."

    else:
        response = "I'm here for you. Tell me more about how you're feeling."

    return response, emotion