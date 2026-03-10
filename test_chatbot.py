from chatbot.chatbot_engine import generate_response

while True:

    user_input = input("You: ")

    response, emotion = generate_response(user_input)

    print("Detected Emotion:", emotion)
    print("Bot:", response)