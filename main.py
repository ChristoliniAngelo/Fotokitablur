import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"  
import pygame
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
def find_sound_file():
    audio_extensions = (".mp3", ".wav", ".ogg", ".m4a")
    candidates = sorted(
        f for f in os.listdir(SCRIPT_DIR)
        if f.lower().endswith(audio_extensions)
    )
    if not candidates:
        return None
    return os.path.join(SCRIPT_DIR, candidates[0])
MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")
BLUR_KSIZE = (35, 35)  


def detect_actual_format(path):
    try:
        with open(path, "rb") as f:
            header = f.read(16)
    except OSError:
        return None

    if header[:3] == b"ID3":
        return "mp3"
    if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        return "mp3"
    # MP4/M4A container: box size (4 byte) diikuti b'ftyp'
    if len(header) >= 8 and header[4:8] == b"ftyp":
        subtype = header[8:12] if len(header) >= 12 else b""
        if subtype.strip(b"\x00 ") in (b"M4A", b"mp42", b"isom", b"M4V"):
            return "m4a/mp4"
        return "mp4-family (unknown subtype)"
    if header[:4] == b"RIFF":
        return "wav"
    if header[:4] == b"OggS":
        return "ogg"
    return "unknown"


def looks_like_valid_mp3(path):
    return detect_actual_format(path) == "mp3"


def init_sound(sound_path):
    pygame.mixer.init()

    if not os.path.exists(sound_path):
        return None

    if not looks_like_valid_mp3(sound_path):
        actual_format = detect_actual_format(sound_path)
        if actual_format and actual_format != "unknown":
            print(f"[WARNING] File {sound_path} sebenarnya berformat "
                  f"'{actual_format}', bukan MP3 -- cuma diberi ekstensi .mp3.\n"
                  f"(strict soal format).\n"
                  f"          Fix: convert ke MP3 ")
        return None

    try:
        return pygame.mixer.Sound(sound_path)
    except pygame.error as e:
        print(f"[WARNING] pygame gagal load {sound_path}: {e}\n"
              f"          Program tetap jalan tapi suara tidak akan diputar.")
        return None


MODEL_DOWNLOAD_URL = ("https://storage.googleapis.com/mediapipe-models/"
                      "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")


def _fail_model_setup(reason):
    print(f"[ERROR] {reason}\n"
          f"        Download model dari:\n"
          f"        {MODEL_DOWNLOAD_URL}\n"
          f"        lalu taruh file 'hand_landmarker.task' hasil download itu\n"
          f"        di folder yang sama dengan script ini (timpa yang lama\n"
          f"        kalau sudah ada, kemungkinan file lama rusak/gagal download).")
    sys.exit(1)


def init_hand_landmarker():
    if not os.path.exists(MODEL_PATH):
        _fail_model_setup(f"Model file tidak ditemukan: {MODEL_PATH}")
    size_bytes = os.path.getsize(MODEL_PATH)
    MIN_EXPECTED_SIZE = 1_000_000  # 1 MB, model asli jauh lebih besar dari ini
    if size_bytes < MIN_EXPECTED_SIZE:
        _fail_model_setup(
            f"Model file di {MODEL_PATH} ukurannya cuma {size_bytes} byte -- "
            f"terlalu kecil untuk model asli (biasanya beberapa MB). "
            f"Ini tanda file gagal download / yang tersimpan adalah halaman "
            f"error, bukan model sungguhan."
        )

    try:
        base_options = BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        return vision.HandLandmarker.create_from_options(options)
    except RuntimeError as e:
        _fail_model_setup(
            f"mediapipe gagal load model file ({e}). File kemungkinan "
            f"corrupt atau bukan format .task yang valid."
        )


def is_finger_extended(landmarks, tip_idx, pip_idx, wrist_idx=0):
    wrist = landmarks[wrist_idx]
    tip = landmarks[tip_idx]
    pip = landmarks[pip_idx]

    dist_tip = ((tip.x - wrist.x) ** 2 + (tip.y - wrist.y) ** 2) ** 0.5
    dist_pip = ((pip.x - wrist.x) ** 2 + (pip.y - wrist.y) ** 2) ** 0.5

    return dist_tip > dist_pip


def is_thumb_folded(landmarks):
    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]
    index_mcp = landmarks[5]

    dist_tip = ((thumb_tip.x - index_mcp.x) ** 2 + (thumb_tip.y - index_mcp.y) ** 2) ** 0.5
    dist_ip = ((thumb_ip.x - index_mcp.x) ** 2 + (thumb_ip.y - index_mcp.y) ** 2) ** 0.5

    return dist_tip < dist_ip


def is_peace_sign(hand_landmarks):
    index_up = is_finger_extended(hand_landmarks, 8, 6)
    middle_up = is_finger_extended(hand_landmarks, 12, 10)
    ring_down = not is_finger_extended(hand_landmarks, 16, 14)
    pinky_down = not is_finger_extended(hand_landmarks, 20, 18)
    thumb_down = is_thumb_folded(hand_landmarks)

    return index_up and middle_up and ring_down and pinky_down and thumb_down


def get_finger_states(hand_landmarks):
    return {
        "index": is_finger_extended(hand_landmarks, 8, 6),
        "middle": is_finger_extended(hand_landmarks, 12, 10),
        "ring": is_finger_extended(hand_landmarks, 16, 14),
        "pinky": is_finger_extended(hand_landmarks, 20, 18),
        "thumb": not is_thumb_folded(hand_landmarks),  
    }


def draw_landmarks(frame, hand_landmarks, w, h):
    for lm in hand_landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)


def main():
    sound_path = sys.argv[1] if len(sys.argv) > 1 else find_sound_file()
    if sound_path is None:
        print(f"[WARNING] Tidak ada argumen sound diberikan, dan tidak ada "
              f"file audio (.mp3/.wav/.ogg/.m4a) ditemukan di folder "
              f"{SCRIPT_DIR}. Program tetap jalan tanpa suara.")
    sound = init_sound(sound_path)
    landmarker = init_hand_landmarker()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak bisa diakses. Cek apakah device dipakai "
              "aplikasi lain atau permission kamera belum diizinkan.")
        sys.exit(1)
    CONSISTENCY_FRAMES = 5 
    raw_streak = 0
    raw_streak_value = False
    gesture_state = False       
    gesture_state_prev = False

    print("Tekan 'q' untuk keluar.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Gagal membaca frame dari kamera.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            result = landmarker.detect(mp_image)

            raw_detected = False
            DEBUG_OVERLAY = os.environ.get("GESTURE_DEBUG") == "1"

            if result.hand_landmarks:
                for hand_landmarks in result.hand_landmarks:
                    if is_peace_sign(hand_landmarks):
                        raw_detected = True

                    if DEBUG_OVERLAY:
                        draw_landmarks(frame, hand_landmarks, w, h)
                        states = get_finger_states(hand_landmarks)
                        y0 = 70
                        for i, (finger, extended) in enumerate(states.items()):
                            color = (0, 255, 0) if extended else (0, 0, 255)
                            label = f"{finger}: {'UP' if extended else 'DOWN'}"
                            cv2.putText(frame, label, (20, y0 + i * 25),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if raw_detected == raw_streak_value:
                raw_streak += 1
            else:
                raw_streak_value = raw_detected
                raw_streak = 1

            if raw_streak >= CONSISTENCY_FRAMES:
                gesture_state = raw_streak_value

            if gesture_state:
                frame = cv2.GaussianBlur(frame, BLUR_KSIZE, 0)
                cv2.putText(frame, "Sok ganteng njir", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            if gesture_state and not gesture_state_prev:
                if sound is not None:
                    sound.play()
            elif not gesture_state and gesture_state_prev:
                if sound is not None:
                    sound.stop()

            gesture_state_prev = gesture_state

            cv2.imshow("Foto Kita Blur", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()