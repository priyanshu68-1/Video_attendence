import streamlit as st
import cv2
import face_recognition
import pandas as pd
import numpy as np
from datetime import datetime
import os
import pickle
from scipy.spatial import distance as dist

# --- Configuration ---
FACES_DIR = "registered_faces"
LOG_FILE = "attendance_log.csv"
ENCODINGS_FILE = "face_encodings.pkl"

# --- Liveness Check Configuration ---
EYE_AR_THRESH = 0.22      # Eye Aspect Ratio threshold for blink
EYE_AR_CONSEC_FRAMES = 2  # Min consecutive frames eye must be closed
BLINKS_REQUIRED = 2       # Number of blinks to be verified

# --- Helper Functions ---

def load_known_faces():
    """
    Loads face encodings from a pickle file for speed.
    If file doesn't exist, it builds it from the registered_faces directory.
    """
    known_face_encodings = []
    known_face_names = []

    # Create directory if it doesn't exist
    if not os.path.exists(FACES_DIR):
        os.makedirs(FACES_DIR)

    # Check if pickle file exists
    if os.path.exists(ENCODINGS_FILE):
        try:
            with open(ENCODINGS_FILE, 'rb') as f:
                known_face_encodings, known_face_names = pickle.load(f)
        except Exception as e:
            st.error(f"Error loading encodings file: {e}. Rebuilding...")
            os.remove(ENCODINGS_FILE) # Remove corrupt file

    # If pickle file doesn't exist or was corrupt, build it
    if not known_face_encodings:
        st.warning("Building face encodings... This may take a moment.")
        for image_name in os.listdir(FACES_DIR):
            name = os.path.splitext(image_name)[0]
            image_path = os.path.join(FACES_DIR, image_name)
            
            try:
                image = face_recognition.load_image_file(image_path)
                encodings = face_recognition.face_encodings(image)
                
                if encodings:
                    known_face_encodings.append(encodings[0])
                    known_face_names.append(name)
            except Exception as e:
                st.error(f"Error processing {image_name}: {e}")
        
        # Save to pickle file for next time
        if known_face_encodings:
            try:
                with open(ENCODINGS_FILE, 'wb') as f:
                    pickle.dump((known_face_encodings, known_face_names), f)
            except Exception as e:
                st.error(f"Error saving encodings file: {e}")

    return known_face_encodings, known_face_names

def register_face(name, image_bytes):
    """
    Saves a new user's image, generates encoding, and updates the pickle file.
    """
    if not name:
        st.error("Please enter a name.")
        return

    try:
        # Save the image
        img_path = os.path.join(FACES_DIR, f"{name}.jpg")
        with open(img_path, 'wb') as f:
            f.write(image_bytes.getbuffer())
        
        # Load image for encoding
        image = face_recognition.load_image_file(img_path)
        new_encoding = face_recognition.face_encodings(image)

        if not new_encoding:
            st.error("No face found in the image. Please try again.")
            os.remove(img_path) # Clean up failed image
            return

        # Update the encodings file
        known_encodings, known_names = load_known_faces()
        
        if name in known_names:
            st.warning(f"Name '{name}' already registered. Updating encoding.")
            idx = known_names.index(name)
            known_encodings[idx] = new_encoding[0]
        else:
            known_encodings.append(new_encoding[0])
            known_names.append(name)
        
        with open(ENCODINGS_FILE, 'wb') as f:
            pickle.dump((known_encodings, known_names), f)
        
        st.success(f"Face for '{name}' registered successfully!")

    except Exception as e:
        st.error(f"An error occurred during registration: {e}")

def mark_attendance(name):
    """
    Logs attendance to the CSV file, checking for recent entries to avoid duplicates.
    """
    now = datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
    
    # Check if marked recently (e.g., within 5 minutes)
    if name in st.session_state.recently_marked:
        last_marked_time = st.session_state.recently_marked[name]
        if (now - last_marked_time).total_seconds() < 300: # 5 minutes
            return # Already marked
    
    # Log the attendance
    try:
        with open(LOG_FILE, 'a') as f:
            # Ensure file is not empty, add header if it is
            if os.stat(LOG_FILE).st_size == 0:
                 f.write("Name,Timestamp\n")
            f.write(f"{name},{timestamp_str}\n")
        
        # Update session state
        st.session_state.recently_marked[name] = now
        st.toast(f"Welcome, {name}! Attendance marked.", icon="✅")

    except Exception as e:
        st.error(f"Error writing to log file: {e}")

def calculate_ear(eye):
    """Calculates the Eye Aspect Ratio (EAR) for liveness detection."""
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# --- Streamlit Session State Initialization ---
if 'recently_marked' not in st.session_state:
    st.session_state.recently_marked = {} # {name: timestamp}

if 'blink_counters' not in st.session_state:
    st.session_state.blink_counters = {} # {name: [frame_count, total_blinks]}

# --- Main App UI ---
st.set_page_config(layout="wide")
st.title("🤖 AI-Based Attendance System")

# Sidebar for navigation
menu = ["Mark Attendance", "Register New User", "View Attendance Log"]
choice = st.sidebar.selectbox("Menu", menu)

# Load known faces once
known_face_encodings, known_face_names = load_known_faces()

# --- Page 1: Register New User ---
if choice == "Register New User":
    st.header("Register a New User")
    
    col1, col2 = st.columns(2)
    
    with col1:
        name = st.text_input("Enter Name:")
        img_file_buffer = st.camera_input("Take a picture", key="camera_reg")

    if img_file_buffer is not None:
        with col2:
            st.image(img_file_buffer, caption="New User Photo")
        
        if st.button("Register User", key="register_btn"):
            with st.spinner("Processing..."):
                register_face(name, img_file_buffer)
                # Force reload of faces after registration
                known_face_encodings, known_face_names = load_known_faces() 

# --- Page 2: Mark Attendance (Main Page) ---
elif choice == "Mark Attendance":
    st.header("Mark Your Attendance")
    st.info("Please look at the camera and blink twice to verify liveness.")
    
    run = st.checkbox("Start Webcam", key="run_cam")
    FRAME_WINDOW = st.image([])
    cap = cv2.VideoCapture(0) # 0 is the default webcam

    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to grab frame from camera.")
            break

        # 1. Convert to RGB (face_recognition uses RGB, OpenCV uses BGR)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 2. Find all face locations, encodings, and landmarks
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        if face_locations:
            face_landmarks_list = face_recognition.face_landmarks(rgb_frame, face_locations)
        else:
            face_landmarks_list = []

        # 3. Loop through each face found
        for (top, right, bottom, left), face_encoding, face_landmarks in zip(face_locations, face_encodings, face_landmarks_list):
            
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"
            color = (0, 0, 255) # Red for Unknown
            liveness_status = ""

            # 4. Find the best match
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                
                # 5. Check Confidence (lower distance is better)
                if matches[best_match_index] and face_distances[best_match_index] < 0.5: # 0.5 is threshold
                    name = known_face_names[best_match_index]
                    
                    # --- LIVENESS CHECK ---
                    if name not in st.session_state.blink_counters:
                        st.session_state.blink_counters[name] = [0, 0] # [frame_count, total_blinks]
                    
                    ear_closed_frames, total_blinks = st.session_state.blink_counters[name]

                    if total_blinks >= BLINKS_REQUIRED:
                        liveness_status = "Verified"
                        color = (0, 255, 0) # Green for Verified
                        mark_attendance(name) # Mark attendance only if verified
                    else:
                        liveness_status = f"Blink: {total_blinks}/{BLINKS_REQUIRED}"
                        color = (0, 255, 255) # Yellow for pending verification

                        # Get eye landmarks
                        left_eye = face_landmarks['left_eye']
                        right_eye = face_landmarks['right_eye']
                        
                        left_ear = calculate_ear(left_eye)
                        right_ear = calculate_ear(right_eye)
                        ear = (left_ear + right_ear) / 2.0

                        # Check for blink
                        if ear < EYE_AR_THRESH:
                            ear_closed_frames += 1
                        else:
                            if ear_closed_frames >= EYE_AR_CONSEC_FRAMES:
                                total_blinks += 1
                            ear_closed_frames = 0
                        
                        st.session_state.blink_counters[name] = [ear_closed_frames, total_blinks]
            
            # --- Draw rectangles and text on the *original* BGR frame ---
            
            # Draw face rectangle
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Draw text background
            cv2.rectangle(frame, (left, bottom - 60), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            
            # Draw text: Name
            cv2.putText(frame, name, (left + 6, bottom - 36), font, 0.8, (255, 255, 255), 1)
            
            # Draw text: Liveness Status
            cv2.putText(frame, liveness_status, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)

        # 6. Display the frame in Streamlit
        FRAME_WINDOW.image(frame, channels="BGR")
    
    cap.release() # Release camera when 'run' is unchecked

# --- Page 3: View Attendance Log ---
elif choice == "View Attendance Log":
    st.header("Attendance Log")
    
    try:
        df = pd.read_csv(LOG_FILE)
        
        if df.empty:
            st.warning("No attendance logged yet.")
        else:
            st.dataframe(df.style.highlight_max(axis=0))

            st.subheader("📊 Summary Dashboard")
            total_registered = len(known_face_names)
            
            # Filter for today
            df['Timestamp'] = pd.to_datetime(df['Timestamp'])
            today_str = datetime.now().strftime("%Y-%m-%d")
            df_today = df[df['Timestamp'].dt.strftime("%Y-%m-%d") == today_str]
            
            # Get unique names present today
            present_today = df_today['Name'].nunique()
            absent_today = total_registered - present_today

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Registered Users", total_registered)
            col2.metric("Present Today", present_today)
            col3.metric("Absent Today", absent_today)

            st.subheader("Today's Attendance")
            st.dataframe(df_today)

    except FileNotFoundError:
        st.warning("Attendance log file not found. No attendance logged yet.")
    except pd.errors.EmptyDataError:
        st.warning("Attendance log is empty.")