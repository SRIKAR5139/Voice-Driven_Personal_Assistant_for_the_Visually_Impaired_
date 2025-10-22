import whisper
import pyttsx3
import speech_recognition as sr
import datetime
import requests
import pickle
import os
import time

# Load trained intent model
with open("intent_model.pkl", "rb") as f:
    vectorizer, clf = pickle.load(f)

# Load Whisper model for speech recognition
print("🔄 Loading Whisper model...")
model = whisper.load_model("base")

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty("rate", 170)

def speak(text):
    print(f"Assistant: {text}")
    engine.say(text)
    engine.runAndWait()

def recognize_speech():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("🎤 Listening... Speak now.")
        r.adjust_for_ambient_noise(source, duration=1)
        try:
            audio = r.listen(source, timeout=8, phrase_time_limit=6)
        except sr.WaitTimeoutError:
            return None
        with open("audio.wav", "wb") as f:
            f.write(audio.get_wav_data())
        return "audio.wav"

def transcribe_audio(file):
    result = model.transcribe(file)
    text = result["text"].lower().strip()
    print(f"You said: {text}")
    return text

def execute_intent(intent):
    if intent == "TIME":
        now = datetime.datetime.now().strftime("%H:%M")
        return f"The current time is {now}."
    elif intent == "WEATHER":
        city = "Hyderabad"
        api_key = "YOUR_API_KEY"  # replace with openweathermap API key
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
        try:
            data = requests.get(url).json()
            temp = data['main']['temp']
            desc = data['weather'][0]['description']
            return f"The temperature in {city} is {temp} degrees Celsius with {desc}."
        except:
            return "Sorry, I couldn't fetch the weather right now."
    elif intent == "READ_MESSAGES":
        return "You have 2 new messages. One from Mom and one from John."
    else:
        return "Sorry, I didn't understand that."

def main():
    speak("Hello! I am your personal voice assistant. You can ask me things like time or weather.")
    time.sleep(1)

    while True:
        try:
            audio_file = recognize_speech()
            if not audio_file:
                speak("I didn't hear anything. Please try again.")
                continue

            text = transcribe_audio(audio_file)
            if not text:
                speak("I didn't catch that. Please speak again.")
                continue

            X = vectorizer.transform([text])
            intent = clf.predict(X)[0]
            response = execute_intent(intent)
            speak(response)

        except Exception as e:
            print("⚠️ Error:", e)
            speak("Sorry, something went wrong. Please say that again.")
            time.sleep(1)

if __name__ == "__main__":
    main()
