from speech import TextToSpeech
import time

tts = TextToSpeech()
tts.speak("Hello Jibin. Text to speech is working.")
time.sleep(4)
tts.stop()
