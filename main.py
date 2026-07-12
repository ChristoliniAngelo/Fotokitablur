import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"  
import pygame
import sys
import time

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

CAPTURE_DIR = os.path.join(SCRIPT_DIR, "fotokitablurimages")
SCREENSHOT_INTERVAL = 2.0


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

    if sound_path is None or not os.path.exists(sound_path):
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
    MIN_EXPECTED_SIZE = 1_000_000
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


def cekrek(frame):
    now = time.time()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    photo_path = os.path.join(
        CAPTURE_DIR, f"foto_{timestamp}_{int(now * 1000) % 1000:03d}.png"
    )
    cv2.imwrite(photo_path, frame)
    print(f"[INFO] Foto disimpan: {photo_path}")
    return photo_path


def mulai_rekam(w, h, fps):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    video_path = os.path.join(CAPTURE_DIR, f"video_{timestamp}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
    print(f"[INFO] Mulai rekam video: {video_path}")
    return writer


def terapkan_blur(frame):
    frame = cv2.GaussianBlur(frame, BLUR_KSIZE, 0)
    cv2.putText(frame, "Sok ganteng njir", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return frame


def main():
    sound_path = sys.argv[1] if len(sys.argv) > 1 else find_sound_file()
    if sound_path is None:
        print(f"[WARNING] Tidak ada argumen sound diberikan, dan tidak ada "
              f"file audio (.mp3/.wav/.ogg/.m4a) ditemukan di folder "
              f"{SCRIPT_DIR}. Program tetap jalan tanpa suara.")
    sound = init_sound(sound_path)
    landmarker = init_hand_landmarker()

    os.makedirs(CAPTURE_DIR, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak bisa diakses. Cek apakah device dipakai "
              "aplikasi lain atau permission kamera belum diizinkan.")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 30.0
        print(f"[WARNING] Kamera tidak melaporkan FPS yang valid, pakai "
              f"asumsi {fps} fps buat video output. Kalau hasil rekaman "
              f"kerasa terlalu cepat/lambat, itu sebabnya.")

    CONSISTENCY_FRAMES = 5
    raw_streak = 0
    raw_streak_value = False
    gesture_state = False
    gesture_state_prev = False

    capturing = False
    capture_start_time = None
    capture_duration = None
    video_writer = None
    last_screenshot_time = None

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

            if result.hand_landmarks:
                for hand_landmarks in result.hand_landmarks:
                    if is_peace_sign(hand_landmarks):
                        raw_detected = True

            if raw_detected == raw_streak_value:
                raw_streak += 1
            else:
                raw_streak_value = raw_detected
                raw_streak = 1

            if raw_streak >= CONSISTENCY_FRAMES:
                gesture_state = raw_streak_value

            if gesture_state and not gesture_state_prev and not capturing:
                capturing = True
                capture_start_time = time.time()
                last_screenshot_time = None

                if sound is not None:
                    sound.play()
                    capture_duration = sound.get_length()
                else:
                    capture_duration = 5.0
                    print("[WARNING] Tidak ada file audio, video capture "
                          "pakai durasi default 5 detik.")

                video_writer = mulai_rekam(w, h, fps)

            if gesture_state:
                frame = terapkan_blur(frame)

            if capturing:
                elapsed = time.time() - capture_start_time
                remaining = max(0, capture_duration - elapsed)
                cv2.putText(frame, f"REC {remaining:.1f}s", (20, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                now = time.time()
                if (last_screenshot_time is None
                        or now - last_screenshot_time >= SCREENSHOT_INTERVAL):
                    cekrek(frame)
                    last_screenshot_time = now

                if video_writer is not None:
                    video_writer.write(frame)

                if elapsed >= capture_duration:
                    capturing = False
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None
                    print("[INFO] Sesi capture selesai (audio/durasi habis).")

            gesture_state_prev = gesture_state

            WINDOW_NAME = "Foto Kita Blur"
            cv2.imshow(WINDOW_NAME, frame)

            key_pressed = cv2.waitKey(1) & 0xFF
            window_closed = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
            if key_pressed == ord("q") or window_closed:
                break
    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
