import platform
import queue
import subprocess
import threading


class TextToSpeech:
    def __init__(self, rate: int = 170, volume: float = 1.0):
        self.enabled = True
        self.queue = queue.Queue()
        self.system = platform.system().lower()
        self.engine = None

        if self.system != "darwin":
            try:
                import pyttsx3
                self.engine = pyttsx3.init()
                self.engine.setProperty("rate", rate)
                self.engine.setProperty("volume", volume)
                print("TTS initialized with pyttsx3.")
            except Exception as exc:
                print(f"pyttsx3 could not start: {exc}")
                self.enabled = False
        else:
            print("TTS initialized with macOS built-in 'say' command.")

        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _speak_macos(self, text: str):
        try:
            subprocess.run(["say", text], check=False)
        except Exception as exc:
            print(f"macOS say command failed: {exc}")

    def _speak_pyttsx3(self, text: str):
        if not self.engine:
            return
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as exc:
            print(f"pyttsx3 speech failed: {exc}")

    def _run(self):
        while True:
            text = self.queue.get()
            if text is None:
                break
            if self.enabled and text:
                if self.system == "darwin":
                    self._speak_macos(text)
                else:
                    self._speak_pyttsx3(text)
            self.queue.task_done()

    def speak(self, text: str):
        if text and self.enabled:
            print(f"Speaking: {text}")
            self.queue.put(text)

    def stop(self):
        self.queue.put(None)
