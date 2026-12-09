# Face Recognition Attendance System

Real-time attendance web app built with **Python, Streamlit, OpenCV and face_recognition**.

## Features
- Admin login
- Register faces through the webcam
- Real-time recognition with IN / OUT entries and On Time / Late status (late after 9:00 AM)
- Unknown-face handling (saved so the admin can register them later)
- Dashboard with metrics and charts (Matplotlib, Seaborn)
- Reports: filter by date range, entry type and name; export to CSV; time-spent analysis

## Tech stack
Python, Streamlit, OpenCV, face_recognition (dlib), Pandas, NumPy, Matplotlib, Seaborn

## How to run
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Default login: `admin` / `password` (change it with the `ATTENDANCE_ADMIN_PASSWORD` environment variable).

## Notes
- Face data and attendance records are stored locally in the `data/` folder (not uploaded to GitHub).
- Diploma final-year project, team of 3, R.C. Technical Institute, 2025.
