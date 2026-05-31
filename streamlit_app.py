
import csv
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


SAMPLES_PATH = Path("gesture_samples/custom_gestures.csv")
MESSAGES_PATH = Path("gesture_samples/gesture_messages.json")
MODEL_PATH = Path("models/custom_gesture_model.joblib")
CHAT_HISTORY_PATH = Path("chat_history.txt")


st.set_page_config(
    page_title="SignSpeak AI",
    page_icon="🖐️",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
:root {
    --card-bg: rgba(255, 255, 255, 0.045);
    --card-border: rgba(255, 255, 255, 0.10);
    --muted: #9ca3af;
    --green-bg: rgba(34, 197, 94, 0.11);
    --green-border: rgba(74, 222, 128, 0.28);
    --blue-bg: rgba(59, 130, 246, 0.12);
    --blue-border: rgba(96, 165, 250, 0.28);
    --yellow-bg: rgba(245, 158, 11, 0.12);
    --yellow-border: rgba(251, 191, 36, 0.28);
    --red-bg: rgba(239, 68, 68, 0.12);
    --red-border: rgba(248, 113, 113, 0.32);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #1f2937 100%);
}

.block-container {
    padding-top: 3rem;
    max-width: 1180px;
}

.hero {
    padding: 1.6rem 1.6rem 1.2rem 1.6rem;
    border-radius: 1.5rem;
    border: 1px solid var(--card-border);
    background: radial-gradient(circle at top left, rgba(239, 68, 68, 0.16), rgba(255, 255, 255, 0.035) 38%, rgba(255, 255, 255, 0.02) 100%);
    margin-bottom: 1.4rem;
}

.main-title {
    font-size: 3.2rem;
    font-weight: 950;
    letter-spacing: -0.055em;
    margin-bottom: 0.25rem;
}

.subtitle {
    font-size: 1.03rem;
    color: var(--muted);
    max-width: 820px;
}

.card {
    padding: 1.15rem 1.25rem;
    border-radius: 1.15rem;
    border: 1px solid var(--card-border);
    background: var(--card-bg);
    box-shadow: 0 10px 30px rgba(0,0,0,0.18);
    margin-bottom: 1rem;
}

.step-card {
    padding: 1rem 1.05rem;
    border-radius: 1.05rem;
    border: 1px solid var(--blue-border);
    background: var(--blue-bg);
    min-height: 130px;
}

.success-card {
    padding: 1rem 1.1rem;
    border-radius: 1rem;
    background: var(--green-bg);
    border: 1px solid var(--green-border);
    margin-bottom: 1rem;
}

.warning-card {
    padding: 1rem 1.1rem;
    border-radius: 1rem;
    background: var(--yellow-bg);
    border: 1px solid var(--yellow-border);
    margin-bottom: 1rem;
}

.danger-card {
    padding: 1rem 1.1rem;
    border-radius: 1rem;
    background: var(--red-bg);
    border: 1px solid var(--red-border);
    margin-bottom: 1rem;
}

.small-muted {
    color: var(--muted);
    font-size: 0.92rem;
}

.big-step {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 2.15rem;
    height: 2.15rem;
    border-radius: 999px;
    background: #ef4444;
    color: white;
    font-weight: 900;
    margin-right: 0.55rem;
}

kbd {
    padding: 0.15rem 0.45rem;
    border-radius: 0.4rem;
    border: 1px solid rgba(255,255,255,0.2);
    background: rgba(255,255,255,0.08);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.10);
    padding: 1rem;
    border-radius: 1rem;
}

.stButton > button {
    border-radius: 0.8rem;
    font-weight: 700;
}

hr {
    border-color: rgba(255,255,255,0.10);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def header():
    st.markdown(
        """
        <div class="hero">
            <div class="main-title">🖐️ SignSpeak AI</div>
            <div class="subtitle">
                A gesture-controlled communication app. Record custom hand signs, train a lightweight model,
                and turn gestures into spoken chat messages.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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


def gesture_table():
    messages = load_messages()
    counts = count_samples_by_label()
    labels = sorted(set(messages.keys()) | set(counts.keys()))

    return pd.DataFrame(
        [
            {
                "Gesture": label,
                "Spoken message": messages.get(label, "(no message mapped)"),
                "Samples": counts.get(label, 0),
            }
            for label in labels
        ]
    )


def run_script_capture(args):
    command = [sys.executable] + args
    return subprocess.run(command, capture_output=True, text=True)


def launch_script(args):
    command = [sys.executable] + args
    subprocess.Popen(command)


def check_runtime_dependencies():
    required = {
        "cv2": "opencv-python",
        "mediapipe": "mediapipe==0.10.21",
        "sklearn": "scikit-learn==1.5.1",
        "joblib": "joblib==1.4.2",
        "pandas": "pandas==2.2.2",
    }
    missing = []

    for module, package in required.items():
        result = subprocess.run(
            [sys.executable, "-c", f"import {module}"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            missing.append(package)

    return missing


def clear_history():
    CHAT_HISTORY_PATH.write_text("SignSpeak AI Chat History\n" + "=" * 30 + "\n\n")


def delete_gesture(label_to_delete):
    messages = load_messages()
    if label_to_delete in messages:
        del messages[label_to_delete]
        save_messages(messages)

    if SAMPLES_PATH.exists():
        temp_path = SAMPLES_PATH.with_suffix(".tmp")
        with SAMPLES_PATH.open("r", newline="", encoding="utf-8") as infile, temp_path.open(
            "w", newline="", encoding="utf-8"
        ) as outfile:
            reader = csv.DictReader(infile)
            writer = csv.DictWriter(outfile, fieldnames=reader.fieldnames)
            writer.writeheader()

            for row in reader:
                if row.get("label") != label_to_delete:
                    writer.writerow(row)

        temp_path.replace(SAMPLES_PATH)


def status_values():
    return {
        "samples": SAMPLES_PATH.exists(),
        "messages": MESSAGES_PATH.exists(),
        "model": MODEL_PATH.exists(),
        "history": CHAT_HISTORY_PATH.exists(),
    }


def sidebar_status():
    status = status_values()
    st.sidebar.markdown("### System Status")
    st.sidebar.markdown(f"{'✅' if status['samples'] else '❌'} Gesture samples")
    st.sidebar.markdown(f"{'✅' if status['messages'] else '❌'} Message mappings")
    st.sidebar.markdown(f"{'✅' if status['model'] else '❌'} Trained model")
    st.sidebar.markdown(f"{'✅' if status['history'] else '❌'} Chat history")


def beginner_tip(text):
    if st.session_state.get("experience_mode", "Beginner") == "Beginner":
        st.info(text)


def expert_box(title, content):
    if st.session_state.get("experience_mode", "Beginner") == "Expert":
        with st.expander(title, expanded=False):
            st.code(content)


with st.sidebar:
    st.markdown("## 🖐️ SignSpeak AI")
    st.caption("Gesture-to-speech communication")

    st.session_state["experience_mode"] = st.radio(
        "Mode",
        ["Beginner", "Expert"],
        horizontal=True,
        help="Beginner mode shows more guidance. Expert mode shows technical details.",
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Quick Tutorial",
            "Record Gesture",
            "Train Model",
            "Launch Chat",
            "Gesture Library",
            "Chat History",
            "Maintenance",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    sidebar_status()


header()


if page == "Home":
    counts = count_samples_by_label()
    df = gesture_table()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Custom Gestures", len(counts))
    col2.metric("Training Samples", sum(counts.values()))
    col3.metric("Model", "Ready" if MODEL_PATH.exists() else "Missing")
    col4.metric("History", "Ready" if CHAT_HISTORY_PATH.exists() else "Missing")

    st.markdown("## What do you want to do?")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="step-card">
                <h3>👋 New user</h3>
                <p>Start with the tutorial. It explains the full workflow in plain English.</p>
                <p><b>Go to:</b> Quick Tutorial</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="step-card">
                <h3>➕ Add signs</h3>
                <p>Create a new custom gesture and map it to a phrase like “I need water”.</p>
                <p><b>Go to:</b> Record Gesture</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="step-card">
                <h3>💬 Use the app</h3>
                <p>Launch chat mode, perform gestures, speak messages, and save history.</p>
                <p><b>Go to:</b> Launch Chat</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("## Current Gesture Library")
    if df.empty:
        st.warning("No custom gestures yet. Use Record Gesture to create your first one.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)

    expert_box(
        "Expert details",
        f"""Python executable: {sys.executable}
Gesture samples: {SAMPLES_PATH}
Message mappings: {MESSAGES_PATH}
Model path: {MODEL_PATH}
History path: {CHAT_HISTORY_PATH}""",
    )


elif page == "Quick Tutorial":
    st.markdown("## Quick Tutorial")

    st.markdown(
        """
        <div class="card">
            <h3>Plain-English version</h3>
            <p>You are teaching the app what your hand signs mean.</p>
            <p>For every custom sign, the app records examples of your hand landmarks, trains a classifier,
            and then uses that model to recognize the sign later.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    steps = [
        ("1", "Record a gesture", "Go to Record Gesture. Give the gesture a short label and a phrase it should speak."),
        ("2", "Capture samples", "A webcam window opens. Press A for auto-capture and hold the sign until samples reach 30."),
        ("3", "Train the model", "Go to Train Model and click Train Model. Do this after adding new gestures."),
        ("4", "Launch chat", "Go to Launch Chat. A webcam chat window opens."),
        ("5", "Send a message", "Show a gesture, press SPACE to add it once, then press S to speak and save it."),
    ]

    for number, title, body in steps:
        st.markdown(
            f"""
            <div class="card">
                <h3><span class="big-step">{number}</span>{title}</h3>
                <p>{body}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Recommended first custom gestures")
    st.dataframe(
        pd.DataFrame(
            [
                {"Gesture label": "need_water", "Message": "I need water", "Gesture idea": "Cup-holding shape"},
                {"Gesture label": "hungry", "Message": "I am hungry", "Gesture idea": "Hand near stomach"},
                {"Gesture label": "pain", "Message": "I am in pain", "Gesture idea": "Two fingers pointed to palm"},
                {"Gesture label": "bathroom", "Message": "I need to use the bathroom", "Gesture idea": "Distinct sign or B-shape"},
                {"Gesture label": "emergency", "Message": "This is an emergency. Please help me.", "Gesture idea": "Clear open-palm stop sign"},
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(
        """
        <div class="warning-card">
            <b>Important:</b> Use gestures that look different from each other. If two signs look almost the same,
            the model may confuse them.
        </div>
        """,
        unsafe_allow_html=True,
    )


elif page == "Record Gesture":
    st.markdown("## Record a Custom Gesture")
    beginner_tip("Use this page when you want to teach the app a new sign, like “I am hungry” or “I need water”.")

    st.markdown(
        """
        <div class="soft-card">
            <b>What happens here?</b><br>
            You enter a label and a phrase. Then a webcam window opens and records hand landmark samples.
            After recording, go to <b>Train Model</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("record_form"):
        col1, col2 = st.columns(2)

        with col1:
            label = st.text_input(
                "Gesture label",
                placeholder="hungry",
                help="Use lowercase words with underscores. Example: need_water, hungry, pain.",
            )
            samples = st.number_input(
                "Samples",
                min_value=5,
                max_value=200,
                value=30,
                step=5,
                help="30 is a good starting point. Use more if gestures are confused.",
            )

        with col2:
            message = st.text_input(
                "Message to speak",
                placeholder="I am hungry",
                help="This is what the app will say when it recognizes the gesture.",
            )
            camera = st.number_input(
                "Camera index",
                min_value=0,
                max_value=5,
                value=0,
                step=1,
                help="Usually 0. If your camera does not open, try 1.",
            )

        submit = st.form_submit_button("Open Recording Window", type="primary")

    st.markdown("### In the recording window")
    st.markdown(
        """
        - Press <kbd>A</kbd> to start auto-capture.
        - Hold your gesture steady while the counter goes up.
        - Slightly vary your hand angle during capture.
        - Press <kbd>Q</kbd> or <kbd>ESC</kbd> to quit early.
        """,
        unsafe_allow_html=True,
    )

    if submit:
        missing = check_runtime_dependencies()
        if missing:
            st.error("Some required packages are missing from this Python environment.")
            st.code("python -m pip install " + " ".join(missing))
        elif not label.strip() or not message.strip():
            st.error("Please enter both a gesture label and a message.")
        else:
            safe_label = label.strip().lower().replace(" ", "_")
            launch_script(
                [
                    "collect_gesture.py",
                    "--label",
                    safe_label,
                    "--message",
                    message.strip(),
                    "--samples",
                    str(int(samples)),
                    "--camera",
                    str(int(camera)),
                ]
            )
            st.success("Recording window launched. After it reaches the target samples, return here and train the model.")

    expert_box(
        "Expert command equivalent",
        'python collect_gesture.py --label hungry --message "I am hungry" --samples 30 --camera 0',
    )


elif page == "Train Model":
    st.markdown("## Train / Retrain Model")
    beginner_tip("Train the model after adding new gestures or deleting old ones.")

    df = gesture_table()

    if df.empty:
        st.warning("No gestures found yet. Record at least two gestures first.")
    elif len(df) < 2:
        st.warning("You need at least two gesture classes before training.")
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.markdown('<div class="success-card">Ready to train. Your gesture library has at least two gesture classes.</div>', unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True, hide_index=True)

        if st.button("Train / Retrain Model", type="primary"):
            missing = check_runtime_dependencies()
            if missing:
                st.error("Some required packages are missing from this Python environment.")
                st.code("python -m pip install " + " ".join(missing))
            else:
                with st.spinner("Training model..."):
                    result = run_script_capture(["train_model.py"])

                st.text_area("Training Output", result.stdout or "(no output)", height=280)

                if result.stderr:
                    st.text_area("Warnings / Errors", result.stderr, height=180)

                if MODEL_PATH.exists():
                    st.success("Model saved successfully. You can now use Launch Chat.")

    expert_box("Expert command equivalent", "python train_model.py")


elif page == "Launch Chat":
    st.markdown("## Launch Chat Mode")
    beginner_tip("Use this page when you are ready to communicate using your trained gestures.")

    if MODEL_PATH.exists():
        st.markdown('<div class="success-card">Custom model found. Your trained gestures are ready.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="warning-card">No custom model found. You can still use built-in gestures, but custom gestures need training first.</div>', unsafe_allow_html=True)

    st.markdown("### Chat window controls")
    st.markdown(
        """
        <div class="card">
            <p><kbd>SPACE</kbd> Add the detected gesture once</p>
            <p><kbd>S</kbd> Send, speak, and save the current phrase</p>
            <p><kbd>C</kbd> Clear the current phrase</p>
            <p><kbd>T</kbd> Toggle speech on/off</p>
            <p><kbd>H</kbd> Clear chat history</p>
            <p><kbd>Q</kbd> or <kbd>ESC</kbd> Quit chat mode</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="warning-card">
            The webcam chat opens in a separate OpenCV window. If you do not see it, check behind your browser window or Mission Control.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Open Webcam Chat Window", type="primary"):
        missing = check_runtime_dependencies()
        if missing:
            st.error("Chat mode cannot launch because required packages are missing.")
            st.code("python -m pip install " + " ".join(missing))
        elif not Path("app.py").exists():
            st.error("app.py is missing from this folder.")
        else:
            launch_script(["app.py"])
            st.success("Chat mode launched. Look for the separate webcam window.")

    expert_box("Expert command equivalent", "python app.py")


elif page == "Gesture Library":
    st.markdown("## Gesture Library")
    beginner_tip("This page shows all custom signs the model can learn from.")

    df = gesture_table()

    if df.empty:
        st.info("No gestures found.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("### Delete a gesture")
        selected = st.selectbox("Choose gesture", [""] + df["Gesture"].tolist())

        if selected:
            st.warning(f"Deleting `{selected}` removes its samples and phrase mapping. Retrain afterward.")
            if st.button("Delete selected gesture"):
                delete_gesture(selected)
                st.success(f"Deleted {selected}. Please retrain the model.")
                st.rerun()

    expert_box(
        "Expert files",
        f"""Samples CSV: {SAMPLES_PATH}
Messages JSON: {MESSAGES_PATH}
Model file: {MODEL_PATH}""",
    )


elif page == "Chat History":
    st.markdown("## Chat History")
    beginner_tip("Every message you send with S is saved here.")

    if CHAT_HISTORY_PATH.exists():
        st.text_area("Saved messages", CHAT_HISTORY_PATH.read_text(), height=360)
    else:
        st.info("No chat history yet.")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Refresh"):
            st.rerun()

    with col2:
        if st.button("Clear Chat History"):
            clear_history()
            st.success("Chat history cleared.")
            st.rerun()


elif page == "Maintenance":
    st.markdown("## Maintenance")
    beginner_tip("Most users do not need this page. Use it only if you want to reset the project.")

    st.markdown(
        """
        <div class="danger-card">
            <b>Danger zone:</b> Resetting training data deletes custom gesture samples, message mappings, and the trained model.
        </div>
        """,
        unsafe_allow_html=True,
    )

    confirm = st.text_input("Type RESET to confirm")
    if st.button("Reset Training Data"):
        if confirm == "RESET":
            for path in [SAMPLES_PATH, MESSAGES_PATH, MODEL_PATH]:
                if path.exists():
                    path.unlink()
            st.success("Training data reset.")
            st.rerun()
        else:
            st.error("Type RESET exactly to confirm.")

    st.divider()
    st.markdown("### Technical details")
    st.code(
        f"""gesture samples: {SAMPLES_PATH}
gesture messages: {MESSAGES_PATH}
trained model: {MODEL_PATH}
chat history: {CHAT_HISTORY_PATH}
python executable: {sys.executable}"""
    )
