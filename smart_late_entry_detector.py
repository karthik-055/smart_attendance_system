from pathlib import Path
from datetime import datetime, date
import time

import cv2  # pyright: ignore[reportMissingImports]
import numpy as np  # pyright: ignore[reportMissingImports]
from openpyxl import Workbook, load_workbook  # pyright: ignore[reportMissingModuleSource]
from openpyxl.styles import Font, PatternFill, Alignment  # pyright: ignore[reportMissingModuleSource]


# --------------------------- SETTINGS ---------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_FILE = MODEL_DIR / "face_model.yml"
LABELS_FILE = MODEL_DIR / "labels.txt"
EXCEL_FILE = BASE_DIR / "attendance.xlsx"

SAMPLES_PER_PERSON = 40
REPORTING_TIME = "08:30:00"       # Change this to your institution's reporting time
# CAMERA_INDEX = 0
RECOGNITION_THRESHOLD = 65        # Lower is stricter; tune for your camera/lighting
RECOGNITION_CONFIRMATIONS = 3     # Require repeated detections before marking attendance

CASCADE_FILE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
FACE_CASCADE = cv2.CascadeClassifier(CASCADE_FILE)
if FACE_CASCADE.empty():
    raise RuntimeError("Could not load the Haar cascade file. Check your OpenCV installation.")


# --------------------------- UTILITIES ---------------------------------

def ensure_folders():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def open_camera():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError(
            "Could not open the webcam. Check the camera connection or change CAMERA_INDEX."
        )
    return camera


def clean_name(name):
    """Create a safe folder/file label from a person's name."""
    return "_".join(name.strip().split())


def get_face(gray_frame):
    faces = FACE_CASCADE.detectMultiScale(
        gray_frame,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(90, 90)
    )
    if len(faces) == 0:
        return None, None

    # Use the largest detected face if more than one is visible.
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    face = gray_frame[y:y + h, x:x + w]
    face = cv2.resize(face, (200, 200))
    return face, (x, y, w, h)


def get_recognizer():
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV face module is missing. Install opencv-contrib-python, "
            "then uninstall the regular opencv-python package if both are installed."
        )
    return cv2.face.LBPHFaceRecognizer_create()


# --------------------------- EXCEL -------------------------------------

def initialize_excel():
    if not EXCEL_FILE.exists():
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Attendance"
        sheet.append(["Name", "Date", "Time", "Status", "Reporting Time"])

        header_fill = PatternFill("solid", fgColor="172554")
        for cell in sheet[1]:
            cell.fill = header_fill
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(horizontal="center")

        sheet.freeze_panes = "A2"
        widths = {"A": 22, "B": 16, "C": 16, "D": 18, "E": 20}
        for column, width in widths.items():
            sheet.column_dimensions[column].width = width

        workbook.save(EXCEL_FILE)


def already_marked_today(person_name):
    initialize_excel()
    workbook = load_workbook(EXCEL_FILE)
    sheet = workbook["Attendance"]
    today = date.today().isoformat()

    for row in sheet.iter_rows(min_row=2, values_only=True):
        name, saved_date = row[0], row[1]
        if name == person_name and str(saved_date)[:10] == today:
            workbook.close()
            return True

    workbook.close()
    return False


def mark_attendance(person_name):
    initialize_excel()

    now = datetime.now()
    today_text = now.date().isoformat()
    time_text = now.strftime("%H:%M:%S")
    reporting = datetime.strptime(REPORTING_TIME, "%H:%M:%S").time()

    if now.time() > reporting:
        status = "LATE"
    else:
        status = "ON TIME"

    if already_marked_today(person_name):
        return "ALREADY MARKED TODAY"
    workbook = load_workbook(EXCEL_FILE)
    sheet = workbook["Attendance"]
    sheet.append([person_name, today_text, time_text, status, REPORTING_TIME])

    row_number = sheet.max_row
    fill_color = "FECACA" if status == "LATE" else "BBF7D0"
    for cell in sheet[row_number]:
        cell.fill = PatternFill("solid", fgColor=fill_color)
        cell.alignment = Alignment(horizontal="center")

    workbook.save(EXCEL_FILE)
    workbook.close()
    return status


# --------------------------- REGISTRATION ------------------------------

def register_person():
    ensure_folders()

    person_name = input("Enter person's name: ").strip()
    if not person_name:
        print("Name cannot be empty.")
        return

    folder_name = clean_name(person_name)
    person_folder = DATASET_DIR / folder_name
    person_folder.mkdir(parents=True, exist_ok=True)

    existing = list(person_folder.glob("*.jpg"))
    sample_count = len(existing)

    if sample_count >= SAMPLES_PER_PERSON:
        print(f"{person_name} already has {sample_count} samples.")
        return

    camera = open_camera()
    print("\nLook at the camera.")
    print(f"Capturing {SAMPLES_PER_PERSON} samples. Press Q to stop.")
    last_capture = 0.0

    try:
        while sample_count < SAMPLES_PER_PERSON:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from webcam.")
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face, box = get_face(gray)

            if box is not None:
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Capture about one sample every 0.2 seconds.
                if face is not None and time.time() - last_capture >= 0.2:
                    sample_count += 1
                    image_path = person_folder / f"{sample_count:03d}.jpg"
                    cv2.imwrite(str(image_path), face)
                    last_capture = time.time()

                cv2.putText(
                    frame, f"Samples: {sample_count}/{SAMPLES_PER_PERSON}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                )
            else:
                cv2.putText(
                    frame, "Face not detected - look at camera",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
                )

            cv2.imshow("Register Person - Q to stop", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Registration saved: {sample_count} samples.")
    if sample_count > 0:
        train_model()


# --------------------------- MODEL TRAINING ----------------------------

def train_model():
    ensure_folders()
    faces = []
    labels = []
    label_names = {}

    person_folders = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])
    if not person_folders:
        print("No registered people found. Register someone first.")
        return

    for label_id, person_folder in enumerate(person_folders):
        label_names[label_id] = person_folder.name
        for image_path in person_folder.glob("*.jpg"):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            image = cv2.resize(image, (200, 200))
            faces.append(image)
            labels.append(label_id)

    if not faces:
        print("No usable face samples found.")
        return

    recognizer = get_recognizer()
    recognizer.train(faces, np.array(labels, dtype=np.int32))
    recognizer.write(str(MODEL_FILE))

    with open(LABELS_FILE, "w", encoding="utf-8") as file:
        for label_id, name in label_names.items():
            file.write(f"{label_id}\t{name}\n")

    print(f"Model trained successfully with {len(faces)} face samples.")


def load_model():
    if not MODEL_FILE.exists() or not LABELS_FILE.exists():
        print("Face model not found. Register a person first.")
        return None, {}

    recognizer = get_recognizer()
    recognizer.read(str(MODEL_FILE))

    labels = {}
    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        for line in file:
            label_text, name = line.rstrip("\n").split("\t", 1)
            labels[int(label_text)] = name

    return recognizer, labels


# --------------------------- LIVE DETECTION ----------------------------

def start_system():
    recognizer, labels = load_model()
    if recognizer is None:
        return

    camera = open_camera()
    detection_counts = {}
    marked_this_session = set()

    print("Late entry detection started. Press Q to quit.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from webcam.")
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = FACE_CASCADE.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(90, 90)
            )

            now_text = datetime.now().strftime("%I:%M:%S %p")
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 105), (40, 0, 0), -1)
            cv2.putText(
                frame, "SMART LATE ENTRY DETECTOR", (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
            )
            cv2.putText(
                frame, now_text, (15, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2
            )

            for (x, y, w, h) in faces:
                face = gray[y:y + h, x:x + w]
                face = cv2.resize(face, (200, 200))
                label_id, confidence = recognizer.predict(face)

                if confidence < RECOGNITION_THRESHOLD and label_id in labels:
                    person_name = labels[label_id]
                    detection_counts[person_name] = detection_counts.get(person_name, 0) + 1

                    if detection_counts[person_name] >= RECOGNITION_CONFIRMATIONS:
                        if person_name not in marked_this_session:
                            status = mark_attendance(person_name)
                            marked_this_session.add(person_name)
                        else:
                            status = "ALREADY MARKED TODAY"

                        display_name = person_name
                        color = (0, 255, 0)
                        cv2.putText(
                            frame, status, (15, 98),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2
                        )
                    else:
                        display_name = "Checking..."
                        color = (0, 200, 255)
                else:
                    display_name = "Unknown"
                    color = (0, 0, 255)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame, display_name, (x, max(125, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
                )

            cv2.imshow("Smart Late Attendance Detector - Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


# --------------------------- MAIN MENU ---------------------------------

def main():
    ensure_folders()
    initialize_excel()

    while True:
        print("\n" + "=" * 45)
        print("       SMART LATE ENTRY DETECTOR")
        print("=" * 45)
        print("1. Register New Person")
        print("2. Start Late Entry Detection")
        print("3. Retrain Face Recognition Model")
        print("4. Exit")

        choice = input("\nSelect option: ").strip()

        try:
            if choice == "1":
                register_person()
            elif choice == "2":
                start_system()
            elif choice == "3":
                train_model()
            elif choice == "4":
                print("Exiting program. Goodbye!")
                break
            else:
                print("Invalid option. Please choose 1, 2, 3 or 4.")
        except RuntimeError as error:
            print(f"\nError: {error}")
        except Exception as error:
            print(f"\nUnexpected error: {error}")


if __name__ == "__main__":
    main()