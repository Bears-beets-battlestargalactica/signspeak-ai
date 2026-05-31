from datetime import datetime
from pathlib import Path


class ChatHistory:
    def __init__(self, history_file: str = "chat_history.txt"):
        self.history_path = Path(history_file)

        if not self.history_path.exists():
            self.history_path.write_text("SignSpeak AI Chat History\n" + "=" * 30 + "\n\n")

    def save_message(self, speaker: str, message: str):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.history_path.open("a", encoding="utf-8") as file:
            file.write(f"[{timestamp}] {speaker}: {message}\n")

    def clear(self):
        self.history_path.write_text("SignSpeak AI Chat History\n" + "=" * 30 + "\n\n")
