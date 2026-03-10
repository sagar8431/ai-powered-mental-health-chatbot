import pandas as pd
import os
from datetime import datetime

FILE_PATH = "data/chat_memory.csv"

def save_chat(message, emotion):

    data = {
        "message": message,
        "emotion": emotion,
        "time": datetime.now()
    }

    df = pd.DataFrame([data])

    # If file doesn't exist create it
    if not os.path.exists(FILE_PATH):
        df.to_csv(FILE_PATH, index=False)

    else:
        df.to_csv(FILE_PATH, mode='a', header=False, index=False)