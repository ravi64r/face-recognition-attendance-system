# app.py - Main Streamlit Application
# Face Recognition Attendance System
import streamlit as st
import cv2
import os
import numpy as np
import pandas as pd
import face_recognition
import pickle
from datetime import datetime
import time
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Set page configuration
st.set_page_config(
    page_title="Face Recognition Attendance System",
    page_icon="📷",
    layout="wide"
)

# Constants and paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(BASE_DIR, 'data', 'faces')
ENCODINGS_FILE = os.path.join(BASE_DIR, 'data', 'encodings.pkl')
ATTENDANCE_FILE = os.path.join(BASE_DIR, 'data', 'attendance.csv')
UNKNOWN_DIR = os.path.join(BASE_DIR, 'data', 'unknown')

# Ensure directories exist
for directory in [FACES_DIR, UNKNOWN_DIR, os.path.join(BASE_DIR, 'data')]:
    if not os.path.exists(directory):
        os.makedirs(directory)

# Initialize session state variables
if 'login_status' not in st.session_state:
    st.session_state.login_status = False
if 'username' not in st.session_state:
    st.session_state.username = ""
if 'current_page' not in st.session_state:
    st.session_state.current_page = "login"

# Admin credentials (demo only - in a real application use a secure database).
# You can override the password without editing code:
#   set ATTENDANCE_ADMIN_PASSWORD=yourpassword   (Windows)
#   export ATTENDANCE_ADMIN_PASSWORD=yourpassword (macOS/Linux)
ADMIN_USERNAME = os.environ.get("ATTENDANCE_ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("ATTENDANCE_ADMIN_PASSWORD", "password")


def rerun():
    """Works on both old and new Streamlit versions."""
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


# Function to load face encodings
def load_encodings():
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, 'rb') as f:
            return pickle.load(f)
    return {"encodings": [], "names": []}


# Function to save face encodings
def save_encodings(encodings_data):
    with open(ENCODINGS_FILE, 'wb') as f:
        pickle.dump(encodings_data, f)


# Function to register a new face
def register_face(name, frame):
    # frame is already captured (BGR image)
    # Convert frame to RGB (face_recognition uses RGB)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect face locations
    face_locations = face_recognition.face_locations(rgb_frame)

    if not face_locations:
        return False, "No face detected. Please try again."

    if len(face_locations) > 1:
        return False, "Multiple faces detected. Please ensure only one face is in the frame."

    # Get face encodings
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    if not face_encodings:
        return False, "Face encoding failed. Try again."

    # Load existing encodings
    encodings_data = load_encodings()

    # Check if person already exists
    if name in encodings_data["names"]:
        # Add additional encoding for the same person
        for i, existing_name in enumerate(encodings_data["names"]):
            if existing_name == name:
                encodings_data["encodings"][i] = np.vstack(
                    [encodings_data["encodings"][i], face_encodings[0]]
                )
                break
    else:
        # Add new person
        encodings_data["encodings"].append(np.array([face_encodings[0]]))
        encodings_data["names"].append(name)

    # Save updated encodings
    save_encodings(encodings_data)

    # Save face image
    face_img_path = os.path.join(
        FACES_DIR, f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    )
    top, right, bottom, left = face_locations[0]
    face_img = frame[top:bottom, left:right]

    # Optional resize
    face_img = cv2.resize(face_img, (224, 224))
    cv2.imwrite(face_img_path, face_img)

    return True, "Face registered successfully!"


# Function to mark attendance with entry type
def mark_attendance(name, entry_type="IN"):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    # Create the attendance dataframe if it doesn't exist
    if not os.path.exists(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=['Name', 'Date', 'Time', 'Status', 'EntryType'])
        df.to_csv(ATTENDANCE_FILE, index=False)

    # Read the attendance file
    df = pd.read_csv(ATTENDANCE_FILE)

    # If EntryType column doesn't exist, add it
    if 'EntryType' not in df.columns:
        df['EntryType'] = 'IN'  # Default for older records
        df.to_csv(ATTENDANCE_FILE, index=False)

    # Check if entry for today already exists with same entry type
    today_entry = df[
        (df['Name'] == name) & (df['Date'] == date) & (df['EntryType'] == entry_type)
    ]

    if today_entry.empty:
        # Determine if late (after 9:00 AM) - only applies to IN entries
        status = 'On Time' if entry_type != "IN" or now.hour < 9 or (
            now.hour == 9 and now.minute == 0) else 'Late'

        # Add new entry
        new_row = {'Name': name, 'Date': date, 'Time': time_str,
                   'Status': status, 'EntryType': entry_type}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        return True, f"{entry_type} attendance marked for {name}. Status: {status}"

    return False, f"{name} already marked {entry_type} attendance today."


# Function to recognize faces in a frame
def recognize_face(frame):
    # Convert frame to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    # Load known encodings
    encodings_data = load_encodings()

    names = []
    confidences = []

    for face_encoding in face_encodings:
        name = "Unknown"
        max_confidence = 0

        # Check if face matches any known faces
        for i, known_encodings in enumerate(encodings_data["encodings"]):
            # Compare face encodings
            matches = face_recognition.compare_faces(
                known_encodings, face_encoding, tolerance=0.6)

            # Calculate face distance (lower is better)
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)

            # Use the known face with the best confidence
            if True in matches:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    confidence = 1 - face_distances[best_match_index]
                    if confidence > max_confidence:
                        max_confidence = confidence
                        name = encodings_data["names"][i]

        names.append(name)
        confidences.append(max_confidence)

    return face_locations, names, confidences


# Function to save unknown faces
def save_unknown_face(frame, face_location):
    # Extract face from frame
    top, right, bottom, left = face_location
    face_img = frame[top:bottom, left:right]

    # Create filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(UNKNOWN_DIR, f"unknown_{timestamp}.jpg")

    # Optional resize
    face_img = cv2.resize(face_img, (224, 224))

    # Save the image
    cv2.imwrite(file_path, face_img)

    return file_path


# Function to display attendance statistics
def attendance_stats():
    if not os.path.exists(ATTENDANCE_FILE):
        return "No attendance data available."

    df = pd.read_csv(ATTENDANCE_FILE)
    if df.empty:
        return "No attendance data available."

    # Create some basic statistics
    total_records = len(df)
    unique_students = df['Name'].nunique()
    date_counts = df['Date'].value_counts().reset_index()
    date_counts.columns = ['Date', 'Count']

    # Status distribution
    status_counts = df['Status'].value_counts()

    # Recent attendance
    df['Date'] = pd.to_datetime(df['Date'])
    recent_attendance = df.sort_values('Date', ascending=False).head(10)

    return df, total_records, unique_students, date_counts, status_counts, recent_attendance


# Login Page
def login_page():
    st.title("Face Recognition Attendance System")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image("https://cdn-icons-png.flaticon.com/512/5087/5087579.png", width=200)

    with col2:
        st.subheader("Admin Login")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login"):
            if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
                st.session_state.login_status = True
                st.session_state.username = username
                st.session_state.current_page = "dashboard"
                rerun()
            else:
                st.error("Invalid username or password")


# Dashboard Page
def dashboard_page():
    st.title("Face Recognition Attendance System")

    # Sidebar with navigation options
    with st.sidebar:
        st.title(f"Welcome, {st.session_state.username}")

        page = st.radio("Navigation", ["Dashboard", "Register New Face",
                                       "Take Attendance", "Reports", "Settings"])

        if st.button("Logout"):
            st.session_state.login_status = False
            st.session_state.username = ""
            st.session_state.current_page = "login"
            rerun()

    # Main content based on selected page
    if page == "Dashboard":
        display_dashboard()
    elif page == "Register New Face":
        register_new_face_page()
    elif page == "Take Attendance":
        take_attendance_page()
    elif page == "Reports":
        reports_page()
    elif page == "Settings":
        settings_page()


# Dashboard content
def display_dashboard():
    st.header("Dashboard")

    # Display attendance statistics if data exists
    result = attendance_stats()

    if isinstance(result, str):
        st.info(result)
    else:
        df, total_records, unique_students, date_counts, status_counts, recent_attendance = result

        # Display key metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", total_records)
        with col2:
            st.metric("Unique Students", unique_students)
        with col3:
            today = datetime.now().strftime("%Y-%m-%d")
            today_in = len(df[(df['Date'].dt.strftime("%Y-%m-%d") == today) &
                              (df['EntryType'] == 'IN')]) if 'EntryType' in df.columns else 0
            st.metric("Today's IN", today_in)
        with col4:
            today_out = len(df[(df['Date'].dt.strftime("%Y-%m-%d") == today) &
                               (df['EntryType'] == 'OUT')]) if 'EntryType' in df.columns else 0
            st.metric("Today's OUT", today_out)

        # Display charts
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Attendance Status Distribution")
            fig, ax = plt.subplots()
            status_counts.plot(kind='pie', autopct='%1.1f%%', ax=ax)
            st.pyplot(fig)

        with col2:
            if 'EntryType' in df.columns:
                st.subheader("Entry Type Distribution")
                entry_counts = df['EntryType'].value_counts()
                fig, ax = plt.subplots()
                entry_counts.plot(kind='pie', autopct='%1.1f%%', ax=ax)
                st.pyplot(fig)

        st.subheader("Recent Attendance Records")
        display_cols = ['Name', 'Date', 'Time', 'Status', 'EntryType'] \
            if 'EntryType' in recent_attendance.columns else ['Name', 'Date', 'Time', 'Status']
        st.dataframe(recent_attendance[display_cols])


def register_new_face_page():
    st.header("Register New Face")
    name = st.text_input("Enter Person's Name")

    col1, col2 = st.columns(2)

    with col1:
        if name:
            st.write("Camera")
            # camera_input opens the webcam in the browser and gives one photo per click.
            photo = st.camera_input("Take a clear, front-facing photo")

            if photo is not None:
                # Convert the uploaded photo to an OpenCV (BGR) image
                file_bytes = np.frombuffer(photo.getvalue(), np.uint8)
                frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                success, message = register_face(name.strip(), frame)
                if success:
                    st.success(message)
                else:
                    st.error(message)
        else:
            st.info("Enter a name first, then take a photo.")

    with col2:
        st.write("Registered Faces")
        # Display list of registered people
        encodings_data = load_encodings()
        if encodings_data["names"]:
            st.write("Currently registered people:")
            for registered_name in sorted(set(encodings_data["names"])):
                st.write(f"- {registered_name}")
        else:
            st.write("No faces registered yet.")


def take_attendance_page():
    st.header("Take Attendance")

    # Entry type selection with color coding
    entry_type = st.radio("Select Attendance Type:", ["IN", "OUT"], horizontal=True)

    # Apply different styling based on entry type
    if entry_type == "IN":
        st.markdown("""
        <div style="padding: 10px; border-radius: 10px; border: 2px solid green;
        background-color: rgba(0, 255, 0, 0.1);">
            <h3 style="color: green;">Recording IN Attendance</h3>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="padding: 10px; border-radius: 10px; border: 2px solid red;
        background-color: rgba(255, 0, 0, 0.1);">
            <h3 style="color: red;">Recording OUT Attendance</h3>
        </div>
        """, unsafe_allow_html=True)

    # Create placeholders
    video_placeholder = st.empty()
    status_placeholder = st.empty()

    # Control buttons
    col1, col2 = st.columns(2)
    with col1:
        start_button = st.button("Start Attendance")
    with col2:
        stop_button = st.button("Stop")

    if start_button:
        # Open webcam
        cap = cv2.VideoCapture(0)

        attendance_marked = set()      # To keep track of marked attendance
        unknown_faces_saved = set()    # To avoid saving the same unknown face repeatedly

        if not cap.isOpened():
            status_placeholder.error("Failed to open webcam. Please check your camera connection.")
        else:
            status_placeholder.info(f"Starting {entry_type} attendance system. Press 'Stop' to end.")

            while not stop_button:
                ret, frame = cap.read()

                if not ret:
                    status_placeholder.error("Failed to capture image from camera.")
                    break

                # Detect and recognize faces
                face_locations, names, confidences = recognize_face(frame)

                # Visual indicators: green overlay for IN, red overlay for OUT
                overlay = frame.copy()
                if entry_type == "IN":
                    border_color = (0, 255, 0)  # Green
                    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 30), (0, 150, 0), -1)
                    cv2.putText(overlay, "IN MODE", (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (255, 255, 255), 2)
                else:
                    border_color = (0, 0, 255)  # Red
                    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 30), (150, 0, 0), -1)
                    cv2.putText(overlay, "OUT MODE", (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (255, 255, 255), 2)

                # Add a colored border based on entry type
                frame = cv2.copyMakeBorder(overlay, 10, 10, 10, 10, cv2.BORDER_CONSTANT,
                                           value=border_color)

                # Draw rectangles around faces and display names
                for i, ((top, right, bottom, left), name, confidence) in enumerate(
                        zip(face_locations, names, confidences)):
                    # Adjust coordinates for border
                    top += 10
                    right += 10
                    bottom += 10
                    left += 10

                    face_id = f"{top}_{right}_{bottom}_{left}"

                    # Set rectangle color based on recognition status
                    if name == "Unknown":
                        rect_color = (0, 0, 255)  # Red for unknown faces

                        # Save unknown face if not already saved
                        if face_id not in unknown_faces_saved:
                            unknown_face_path = save_unknown_face(
                                frame, (top - 10, right - 10, bottom - 10, left - 10))
                            unknown_faces_saved.add(face_id)
                            status_placeholder.warning(
                                f"⚠️ Unknown face detected! Saved to: {unknown_face_path}")
                    else:
                        rect_color = border_color  # Green/Red based on entry type

                    # Draw rectangle
                    cv2.rectangle(frame, (left, top), (right, bottom), rect_color, 2)

                    # Draw label with confidence for known faces
                    label_text = name
                    if name != "Unknown":
                        label_text = f"{name} ({confidence:.2f})"

                    cv2.rectangle(frame, (left, bottom - 35), (right, bottom),
                                  rect_color, cv2.FILLED)
                    cv2.putText(frame, label_text, (left + 6, bottom - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)

                    # Mark attendance if not already marked and not unknown
                    if name != "Unknown" and name not in attendance_marked:
                        success, message = mark_attendance(name, entry_type)
                        # Remember the person either way so we don't re-check every frame
                        attendance_marked.add(name)
                        if success:
                            status_placeholder.success(message)
                        else:
                            status_placeholder.info(message)
                    elif name == "Unknown" and face_id not in attendance_marked:
                        status_placeholder.error(
                            "⚠️ Attendance failed: Unknown face detected. Please register first.")
                        attendance_marked.add(face_id)  # Prevent repeated messages

                # Display frame
                video_placeholder.image(frame, channels="BGR",
                                        caption=f"{entry_type} Attendance System")

                # Short pause
                time.sleep(0.1)

            # Clean up
            cap.release()
            status_placeholder.info("Attendance system stopped.")


# Reports page with name search functionality
def reports_page():
    st.header("Attendance Reports")

    if not os.path.exists(ATTENDANCE_FILE):
        st.info("No attendance data available.")
        return

    df = pd.read_csv(ATTENDANCE_FILE)
    if df.empty:
        st.info("No attendance data available.")
        return

    # Convert Date to datetime
    df['Date'] = pd.to_datetime(df['Date'])

    # Create tabs for different search/filter options
    tabs = st.tabs(["Date Range Filter", "Name Search"])

    with tabs[0]:
        st.subheader("Filter by Date Range")
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", df['Date'].min())
        with col2:
            end_date = st.date_input("End Date", df['Date'].max())

        # Entry type filter (if column exists)
        if 'EntryType' in df.columns:
            entry_type_filter = st.multiselect(
                "Entry Type",
                options=["IN", "OUT"],
                default=["IN", "OUT"]
            )
            mask = (
                (df['Date'] >= pd.Timestamp(start_date)) &
                (df['Date'] <= pd.Timestamp(end_date)) &
                (df['EntryType'].isin(entry_type_filter))
            )
        else:
            mask = (df['Date'] >= pd.Timestamp(start_date)) & (df['Date'] <= pd.Timestamp(end_date))

        base_df = df[mask]

    with tabs[1]:
        st.subheader("Search by Name")

        # Get list of unique names
        unique_names = sorted(df['Name'].unique())

        # Name search functionality
        selected_name = st.selectbox("Select Member Name", ["All"] + list(unique_names))

        # Optional extra date range for the name search
        use_date_range = st.checkbox("Filter by Date Range")

        filtered_df = base_df

        if use_date_range:
            col1, col2 = st.columns(2)
            with col1:
                name_start_date = st.date_input("Start Date (Name Search)",
                                                df['Date'].min(), key="name_start")
            with col2:
                name_end_date = st.date_input("End Date (Name Search)",
                                              df['Date'].max(), key="name_end")

            filtered_df = filtered_df[
                (filtered_df['Date'] >= pd.Timestamp(name_start_date)) &
                (filtered_df['Date'] <= pd.Timestamp(name_end_date))
            ]

        # Apply name filter
        if selected_name != "All":
            filtered_df = filtered_df[filtered_df['Name'] == selected_name]

    # Display filtered data
    st.subheader("Filtered Attendance Records")
    if filtered_df.empty:
        st.info("No records found matching your criteria.")
    else:
        st.dataframe(filtered_df)

        # Show record count
        st.info(f"Found {len(filtered_df)} records.")

        # Download option
        csv = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "Download Report as CSV",
            csv,
            "attendance_report.csv",
            "text/csv",
            key='download-csv'
        )

    # Only show visualizations if there's data
    if not filtered_df.empty:
        st.subheader("Attendance Visualizations")

        if 'EntryType' in filtered_df.columns:
            # Attendance by date and entry type
            daily_counts = filtered_df.groupby(
                [filtered_df['Date'].dt.date, 'EntryType']).size().unstack(fill_value=0)
            st.subheader("Daily Attendance by Entry Type")

            fig, ax = plt.subplots(figsize=(10, 6))
            daily_counts.plot(kind='bar', ax=ax)
            plt.xticks(rotation=45)
            plt.ylabel("Number of Attendees")
            plt.legend(title="Entry Type")
            st.pyplot(fig)

            # Entry type distribution
            st.subheader("Entry Type Distribution")
            entry_counts = filtered_df['EntryType'].value_counts()

            fig, ax = plt.subplots()
            entry_counts.plot(kind='pie', autopct='%1.1f%%', ax=ax)
            st.pyplot(fig)

            # Time analysis for IN/OUT pairs
            if 'IN' in filtered_df['EntryType'].values and 'OUT' in filtered_df['EntryType'].values:
                st.subheader("Time Spent Analysis")
                st.info("This feature shows how long people stayed based on their IN and OUT records.")

                time_analysis = []
                for name in filtered_df['Name'].unique():
                    for date in filtered_df['Date'].dt.date.unique():
                        person_day = filtered_df[(filtered_df['Name'] == name) &
                                                 (filtered_df['Date'].dt.date == date)]

                        in_record = person_day[person_day['EntryType'] == 'IN']
                        out_record = person_day[person_day['EntryType'] == 'OUT']

                        if not in_record.empty and not out_record.empty:
                            in_time = pd.to_datetime(
                                in_record.iloc[0]['Date'].strftime('%Y-%m-%d') + ' ' +
                                in_record.iloc[0]['Time'])
                            out_time = pd.to_datetime(
                                out_record.iloc[0]['Date'].strftime('%Y-%m-%d') + ' ' +
                                out_record.iloc[0]['Time'])

                            if out_time > in_time:  # Valid pair
                                duration = out_time - in_time
                                hours = duration.total_seconds() / 3600

                                time_analysis.append({
                                    'Name': name,
                                    'Date': date,
                                    'In Time': in_record.iloc[0]['Time'],
                                    'Out Time': out_record.iloc[0]['Time'],
                                    'Hours': round(hours, 2)
                                })

                if time_analysis:
                    time_df = pd.DataFrame(time_analysis)
                    st.dataframe(time_df)

                    # Average hours by person
                    avg_hours = time_df.groupby('Name')['Hours'].mean().reset_index()

                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.barplot(x='Name', y='Hours', data=avg_hours, ax=ax)
                    plt.xticks(rotation=45)
                    plt.ylabel("Average Hours")
                    plt.title("Average Time Spent by Person")
                    st.pyplot(fig)
                else:
                    st.info("No matching IN/OUT pairs found in the selected date range.")
        else:
            # Attendance by date only (for old data)
            daily_counts = filtered_df.groupby(filtered_df['Date'].dt.date).size()
            st.subheader("Daily Attendance")

            fig, ax = plt.subplots(figsize=(10, 6))
            daily_counts.plot(kind='bar', ax=ax)
            plt.xticks(rotation=45)
            plt.ylabel("Number of Attendees")
            st.pyplot(fig)

            # Attendance status distribution
            st.subheader("Status Distribution")
            status_counts = filtered_df['Status'].value_counts()

            fig, ax = plt.subplots()
            status_counts.plot(kind='pie', autopct='%1.1f%%', ax=ax)
            st.pyplot(fig)


def settings_page():
    st.header("Settings")

    # Create tabs for different settings
    tabs = st.tabs(["Database Management", "Unknown Faces", "System Updates"])

    with tabs[0]:
        st.subheader("Database Management")

        # Option to reset database
        if st.button("Reset Attendance Database"):
            if os.path.exists(ATTENDANCE_FILE):
                os.remove(ATTENDANCE_FILE)
                st.success("Attendance database reset successfully.")
            else:
                st.info("No attendance database to reset.")

        # Option to remove person
        st.subheader("Remove Person")

        encodings_data = load_encodings()
        if not encodings_data["names"]:
            st.info("No registered people to remove.")
        else:
            person_to_remove = st.selectbox("Select person to remove",
                                            sorted(set(encodings_data["names"])))

            if st.button("Remove Selected Person"):
                # Find all indices of the person
                indices_to_remove = [i for i, n in enumerate(encodings_data["names"])
                                     if n == person_to_remove]

                # Remove the person from both lists
                for i in sorted(indices_to_remove, reverse=True):
                    encodings_data["encodings"].pop(i)
                    encodings_data["names"].pop(i)

                # Save updated encodings
                save_encodings(encodings_data)

                # Remove face images
                for file in os.listdir(FACES_DIR):
                    if file.startswith(f"{person_to_remove}_"):
                        os.remove(os.path.join(FACES_DIR, file))

                st.success(f"{person_to_remove} removed successfully.")

    with tabs[1]:
        st.subheader("Unknown Faces")

        # Display unknown faces
        unknown_files = os.listdir(UNKNOWN_DIR) if os.path.exists(UNKNOWN_DIR) else []

        if not unknown_files:
            st.info("No unknown faces detected yet.")
        else:
            st.write(f"Found {len(unknown_files)} unknown face(s):")

            # Create a grid to display unknown faces
            cols = st.columns(3)

            for i, file in enumerate(unknown_files):
                file_path = os.path.join(UNKNOWN_DIR, file)
                col_idx = i % 3

                with cols[col_idx]:
                    # Display image
                    image = Image.open(file_path)
                    st.image(image, caption=file)

                    # Option to register this face
                    if st.button("Register This Face", key=f"reg_{i}"):
                        st.session_state.unknown_face_to_register = file_path
                        st.session_state.current_page = "register_unknown"
                        rerun()

            # Option to clear all unknown faces
            if st.button("Clear All Unknown Faces"):
                for file in unknown_files:
                    os.remove(os.path.join(UNKNOWN_DIR, file))
                st.success("All unknown faces cleared.")
                rerun()

    with tabs[2]:
        st.subheader("System Updates")

        # Update existing attendance records option
        if os.path.exists(ATTENDANCE_FILE):
            df = pd.read_csv(ATTENDANCE_FILE)
            if 'EntryType' not in df.columns:
                if st.button("Add Entry Type to Existing Records"):
                    df['EntryType'] = 'IN'  # Default for older records
                    df.to_csv(ATTENDANCE_FILE, index=False)
                    st.success("Entry Type added to existing records.")
            else:
                st.info("Attendance records already have Entry Type information.")
        else:
            st.info("No attendance database exists yet.")


def register_unknown_face_page():
    st.header("Register Unknown Face")

    if "unknown_face_to_register" not in st.session_state:
        st.error("No unknown face selected.")
        if st.button("Back to Dashboard"):
            st.session_state.current_page = "dashboard"
            rerun()
        return

    # Get the path of the unknown face
    unknown_face_path = st.session_state.unknown_face_to_register

    # Display the face
    image = Image.open(unknown_face_path)
    st.image(image, caption="Unknown Face")

    # Input field for name
    name = st.text_input("Enter Person's Name")

    # Register button
    if name and st.button("Register Face"):
        # Load the image
        frame = cv2.imread(unknown_face_path)

        # Register the face
        success, message = register_face(name.strip(), frame)

        if success:
            # Remove from unknown directory
            os.remove(unknown_face_path)

            # Clear session state and go back to the dashboard
            del st.session_state.unknown_face_to_register
            st.session_state.current_page = "dashboard"
            rerun()
        else:
            st.error(message)

    # Cancel button
    if st.button("Cancel"):
        if "unknown_face_to_register" in st.session_state:
            del st.session_state.unknown_face_to_register
        st.session_state.current_page = "dashboard"
        rerun()


# Function to update existing database with EntryType if needed
def update_attendance_database():
    if os.path.exists(ATTENDANCE_FILE):
        df = pd.read_csv(ATTENDANCE_FILE)
        if 'EntryType' not in df.columns:
            df['EntryType'] = 'IN'  # Set default for existing records
            df.to_csv(ATTENDANCE_FILE, index=False)
            return True
    return False


# Main application flow
def main():
    # Update database if needed
    update_attendance_database()

    if not st.session_state.login_status:
        login_page()
    elif st.session_state.current_page == "register_unknown":
        register_unknown_face_page()
    else:
        dashboard_page()


if __name__ == "__main__":
    main()
