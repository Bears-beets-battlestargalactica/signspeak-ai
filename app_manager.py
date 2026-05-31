
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

SAMPLES_PATH = Path("gesture_samples/custom_gestures.csv")
MESSAGES_PATH = Path("gesture_samples/gesture_messages.json")
MODEL_PATH = Path("models/custom_gesture_model.joblib")
CHAT_HISTORY_PATH = Path("chat_history.txt")


def run_command(command):
    print()
    print("Running:")
    print(" ".join(command))
    print()
    try:
        subprocess.run(command, check=False)
    except KeyboardInterrupt:
        print("\nCommand interrupted.")


def pause():
    input("\nPress Enter to return to the menu...")


def load_messages():
    if not MESSAGES_PATH.exists():
        return {}
    try:
        return json.loads(MESSAGES_PATH.read_text())
    except Exception:
        return {}


def save_messages(messages):
    MESSAGES_PATH.parent.mkdir(exist_ok=True)
    MESSAGES_PATH.write_text(json.dumps(messages, indent=2))


def count_samples_by_label():
    counts = {}
    if not SAMPLES_PATH.exists():
        return counts

    with SAMPLES_PATH.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            label = row.get("label")
            if label:
                counts[label] = counts.get(label, 0) + 1
    return counts


def show_status():
    messages = load_messages()
    counts = count_samples_by_label()

    print("\n" + "=" * 60)
    print("SignSpeak AI - Project Status")
    print("=" * 60)
    print(f"Gesture sample file: {'FOUND' if SAMPLES_PATH.exists() else 'MISSING'}")
    print(f"Gesture message file: {'FOUND' if MESSAGES_PATH.exists() else 'MISSING'}")
    print(f"Trained model: {'FOUND' if MODEL_PATH.exists() else 'MISSING'}")
    print(f"Chat history: {'FOUND' if CHAT_HISTORY_PATH.exists() else 'MISSING'}")

    print("\nGesture library:")
    if not messages and not counts:
        print("  No custom gestures added yet.")
    else:
        all_labels = sorted(set(messages.keys()) | set(counts.keys()))
        for label in all_labels:
            print(f"  - {label}")
            print(f"    Message: {messages.get(label, '(no message mapped)')}")
            print(f"    Samples: {counts.get(label, 0)}")
    print("=" * 60)


def add_custom_gesture():
    print("\nAdd Custom Gesture")
    print("-" * 60)

    label = input("Gesture label, e.g., need_water, hungry, pain: ").strip().lower().replace(" ", "_")
    if not label:
        print("Label cannot be empty.")
        return

    message = input("Message this gesture should say: ").strip()
    if not message:
        print("Message cannot be empty.")
        return

    samples_raw = input("How many samples? Press Enter for 30: ").strip()
    try:
        samples = int(samples_raw) if samples_raw else 30
    except ValueError:
        print("Invalid sample count. Using 30.")
        samples = 30

    camera_raw = input("Camera index? Press Enter for 0: ").strip()
    try:
        camera = int(camera_raw) if camera_raw else 0
    except ValueError:
        print("Invalid camera index. Using 0.")
        camera = 0

    run_command([
        sys.executable,
        "collect_gesture.py",
        "--label", label,
        "--message", message,
        "--samples", str(samples),
        "--camera", str(camera),
    ])

    print("\nGesture collection finished.")
    print("Choose option 3 to train/retrain the model before using this gesture.")


def train_model():
    counts = count_samples_by_label()
    if len(counts) < 2:
        print("\nYou need at least 2 custom gestures before training.")
        print("Choose option 2 to add more gestures first.")
        return
    run_command([sys.executable, "train_model.py"])


def start_chat():
    print("\nStarting SignSpeak AI chat mode...")
    print("Click the webcam window once before pressing keys.")
    print("SPACE=add gesture once | S=send/speak/save | C=clear | T=speech | H=history | Q/ESC=quit")
    run_command([sys.executable, "app.py"])


def view_gesture_library():
    print("\nGesture Library")
    print("-" * 60)

    messages = load_messages()
    counts = count_samples_by_label()

    if not messages and not counts:
        print("No gestures found.")
        return

    all_labels = sorted(set(messages.keys()) | set(counts.keys()))
    for i, label in enumerate(all_labels, 1):
        print(f"{i}. {label}")
        print(f"   Message: {messages.get(label, '(no message mapped)')}")
        print(f"   Samples: {counts.get(label, 0)}")


def delete_gesture():
    print("\nDelete Gesture")
    print("-" * 60)

    messages = load_messages()
    counts = count_samples_by_label()
    all_labels = sorted(set(messages.keys()) | set(counts.keys()))

    if not all_labels:
        print("No gestures to delete.")
        return

    for i, label in enumerate(all_labels, 1):
        print(f"{i}. {label} ({counts.get(label, 0)} samples)")

    choice = input("Choose gesture number to delete, or press Enter to cancel: ").strip()
    if not choice:
        return

    try:
        label_to_delete = all_labels[int(choice) - 1]
    except Exception:
        print("Invalid choice.")
        return

    confirm = input(f"Delete '{label_to_delete}'? Type DELETE to confirm: ").strip()
    if confirm != "DELETE":
        print("Cancelled.")
        return

    if label_to_delete in messages:
        del messages[label_to_delete]
        save_messages(messages)

    if SAMPLES_PATH.exists():
        temp_path = SAMPLES_PATH.with_suffix(".tmp")
        with SAMPLES_PATH.open("r", newline="", encoding="utf-8") as infile, temp_path.open("w", newline="", encoding="utf-8") as outfile:
            reader = csv.DictReader(infile)
            writer = csv.DictWriter(outfile, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row.get("label") != label_to_delete:
                    writer.writerow(row)
        temp_path.replace(SAMPLES_PATH)

    print(f"Deleted gesture: {label_to_delete}")
    print("Choose option 3 to retrain the model so deletion takes effect.")


def view_chat_history():
    print("\nChat History")
    print("-" * 60)
    if not CHAT_HISTORY_PATH.exists():
        print("No chat history found.")
        return
    print(CHAT_HISTORY_PATH.read_text())


def clear_chat_history():
    confirm = input("\nType CLEAR to erase chat_history.txt: ").strip()
    if confirm != "CLEAR":
        print("Cancelled.")
        return
    CHAT_HISTORY_PATH.write_text("SignSpeak AI Chat History\n" + "=" * 30 + "\n\n")
    print("Chat history cleared.")


def reset_training_data():
    print("\nThis deletes custom gesture samples, message mappings, and the trained model.")
    confirm = input("Type RESET to delete all custom training data: ").strip()
    if confirm != "RESET":
        print("Cancelled.")
        return
    for path in [SAMPLES_PATH, MESSAGES_PATH, MODEL_PATH]:
        if path.exists():
            path.unlink()
            print(f"Deleted {path}")
    print("Training data reset.")


def export_project_snapshot():
    export_name = input("\nSnapshot folder name? Press Enter for signspeak_snapshot: ").strip() or "signspeak_snapshot"
    export_path = Path(export_name)
    if export_path.exists():
        print(f"{export_path} already exists. Choose another name.")
        return
    ignore = shutil.ignore_patterns("venv", "__pycache__", "*.pyc", ".DS_Store")
    shutil.copytree(Path("."), export_path, ignore=ignore)
    print(f"Exported snapshot to: {export_path.resolve()}")


def print_menu():
    print("\n" + "=" * 60)
    print("SignSpeak AI - App Manager")
    print("=" * 60)
    print("1. Show project status")
    print("2. Add custom gesture")
    print("3. Train/retrain model")
    print("4. Start chat mode")
    print("5. View gesture library")
    print("6. Delete a gesture")
    print("7. View chat history")
    print("8. Clear chat history")
    print("9. Reset all custom training data")
    print("10. Export project snapshot")
    print("0. Exit")
    print("=" * 60)


def main():
    while True:
        print_menu()
        choice = input("Choose an option: ").strip()

        if choice == "1":
            show_status()
            pause()
        elif choice == "2":
            add_custom_gesture()
            pause()
        elif choice == "3":
            train_model()
            pause()
        elif choice == "4":
            start_chat()
            pause()
        elif choice == "5":
            view_gesture_library()
            pause()
        elif choice == "6":
            delete_gesture()
            pause()
        elif choice == "7":
            view_chat_history()
            pause()
        elif choice == "8":
            clear_chat_history()
            pause()
        elif choice == "9":
            reset_training_data()
            pause()
        elif choice == "10":
            export_project_snapshot()
            pause()
        elif choice == "0":
            print("Goodbye.")
            break
        else:
            print("Invalid option.")
            pause()


if __name__ == "__main__":
    main()
