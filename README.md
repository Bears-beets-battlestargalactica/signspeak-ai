# SignSpeak AI

SignSpeak AI is a gesture-controlled chatting system that lets users train custom hand gestures and map them to spoken chat messages.

## What It Does

```text
Webcam → MediaPipe hand landmarks → Custom gesture classifier → Chat text → Text-to-speech → Saved history
```

## Main Features

- Real-time hand gesture detection
- Built-in gesture recognition
- Custom gesture training
- Add many custom gestures
- Gesture library view
- Delete gestures
- Train/retrain model
- Text-to-speech output
- Chat history saving
- Menu-based app manager

## Quick Start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app_manager.py
```

## Recommended Workflow

Use the menu:

```text
1. Show project status
2. Add custom gesture
3. Train/retrain model
4. Start chat mode
5. View gesture library
6. Delete a gesture
7. View chat history
8. Clear chat history
9. Reset all custom training data
10. Export project snapshot
0. Exit
```

## Chat Mode Controls

```text
SPACE = add currently detected gesture once
S     = send + speak + save
C     = clear current phrase
T     = toggle speech
H     = clear chat history
Q/ESC = quit
```

## Custom Gesture Tips

- Start with 5–10 gestures.
- Use visually distinct hand shapes.
- Collect at least 30 samples per gesture.
- Slightly vary your hand angle while collecting.
- Retrain after adding or deleting gestures.

## Portfolio Resume Bullet

Built SignSpeak AI, an accessibility-focused gesture-controlled chat system using OpenCV, MediaPipe hand landmarks, scikit-learn custom gesture classification, local text-to-speech, and chat history persistence.
