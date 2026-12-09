# utils.py - helper functions (optional: batch-train from a folder of images)
import os
import pickle
import face_recognition
import cv2
import numpy as np
from tqdm import tqdm


def train_face_model(faces_dir, encodings_file):
    """
    Train face recognition model using images in the faces directory
    and save encodings to a pickle file.
    Image file names must look like:  name_anything.jpg  (e.g. ravi_001.jpg)
    """
    print("Training face recognition model...")

    # Initialize lists to store encodings and names
    encodings_data = {"encodings": [], "names": []}

    # Walk through the directory containing face images
    file_paths = []
    for root, dirs, files in os.walk(faces_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_paths.append(os.path.join(root, file))

    # Process each image and extract face encodings
    for img_path in tqdm(file_paths, desc="Processing Faces"):
        # Extract person name from filename
        name = os.path.basename(img_path).split('_')[0]

        # Load image and convert from BGR to RGB (face_recognition uses RGB)
        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Could not read image {img_path}")
            continue

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Detect face locations
        face_locations = face_recognition.face_locations(rgb_image)

        if not face_locations:
            print(f"Warning: No face detected in {img_path}")
            continue

        face_encodings = face_recognition.face_encodings(rgb_image, face_locations)

        # Check if person already exists in the encodings
        if name in encodings_data["names"]:
            for i, existing_name in enumerate(encodings_data["names"]):
                if existing_name == name:
                    # Append new encoding to existing person's encodings
                    encodings_data["encodings"][i] = np.append(
                        encodings_data["encodings"][i],
                        [face_encodings[0]],
                        axis=0
                    )
                    break
        else:
            # Add new person
            encodings_data["encodings"].append(np.array([face_encodings[0]]))
            encodings_data["names"].append(name)

    # Save encodings to file
    with open(encodings_file, 'wb') as f:
        pickle.dump(encodings_data, f)

    print(f"Model training completed. {len(set(encodings_data['names']))} people registered.")
    return encodings_data


def recognize_faces_in_image(image_path, encodings_file):
    """
    Recognize faces in an image using trained encodings
    """
    # Load the encodings
    with open(encodings_file, 'rb') as f:
        encodings_data = pickle.load(f)

    # Load the image
    image = cv2.imread(image_path)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Detect faces in the image
    face_locations = face_recognition.face_locations(rgb_image)
    face_encodings = face_recognition.face_encodings(rgb_image, face_locations)

    names = []

    # Loop over each face found in the image
    for face_encoding in face_encodings:
        name = "Unknown"

        # Check if the face matches any known faces
        for i, known_encodings in enumerate(encodings_data["encodings"]):
            matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)

            if True in matches:
                name = encodings_data["names"][i]
        names.append(name)

    return face_locations, names, image
