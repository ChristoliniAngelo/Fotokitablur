"""
Gesture-triggered blur filter + sound.

PENTING - riwayat masalah yang membentuk desain ini:
mediapipe menghapus namespace legacy `mp.solutions.hands` dari semua rilis
modern (dikonfirmasi tidak ada di 0.10.33 maupun 0.10.35 -- bukan cuma versi
terbaru). Script ini pakai Tasks API resmi (`mediapipe.tasks.python.vision`)
sebagai gantinya. Konsekuensinya: butuh file model `.task` terpisah yang
TIDAK bundled otomatis -- lihat instruksi setup di bawah.

Logika deteksi gesture:
- Gesture "peace sign" = jari telunjuk & tengah TERANGKAT (extended),
  sedangkan jari manis, kelingking, dan jempol TERTEKUK (folded).
  Cek "semua 5 jari" perlu, karena kalau hanya index+middle up tanpa cek
  jari lain turun, "open palm" (semua jari terangkat) juga false-positive
  terdeteksi sebagai peace sign.
- Saat gesture terdeteksi -> frame diblur (GaussianBlur seluruh frame).
- Sound dimainkan SEKALI setiap transisi (tidak terdeteksi -> terdeteksi),
  bukan tiap frame, supaya tidak spam audio ~30x/detik.

SETUP WAJIB SEBELUM JALAN:
1. Download model landmark tangan (file .task) dari:
   https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
   (buka link itu di browser, akan otomatis download)
2. Taruh file `hand_landmarker.task` itu di folder yang sama dengan script ini.
3. Jalankan: python main.py [nama_file_sound.mp3]
   Kalau argumen sound tidak diberikan, default cari "sound.mp3".

CATATAN JUJUR SOAL KETERBATASAN VERIFIKASI:
Kode ini sudah diverifikasi terhadap signature asli class HandLandmarkerOptions
dan struktur HandLandmarkerResult di environment dengan mediapipe 0.10.33
(inspect.signature, bukan tebakan dari memori). TAPI: proses download+load
model .task yang sebenarnya BELUM bisa dites end-to-end oleh saya, karena
storage.googleapis.com diblokir dari sandbox saya. Jadi ada satu tahap
(load_model -> deteksi landmark real) yang secara jujur belum saya buktikan
jalan, meski API surface-nya sudah saya verifikasi benar.

Keterbatasan desain lain:
- Threshold "extended vs folded" pakai perbandingan jarak landmark ke wrist
  (euclidean 2D), bukan sudut sendi -> cukup untuk tangan tegak lurus ke
  kamera, kurang robust kalau tangan diputar miring ekstrem.
- RunningMode dipakai IMAGE (bukan VIDEO/LIVE_STREAM) untuk kesederhanaan;
  ini berarti tracking antar-frame tidak dimanfaatkan, tiap frame dideteksi
  independen. Cukup untuk kasus ini, tapi sedikit lebih berat komputasi
  dibanding mode VIDEO yang bisa reuse tracking state.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"  # suppress "Hello from pygame community" banner
import pygame
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
def find_sound_file():
    """
    Auto-discover file audio di folder script, alih-alih maksa nama file
    exact 'sound.mp3'. Alasan: user berulang kali lupa pass argumen nama
    file dan default hardcoded ke 'sound.mp3' cuma bikin error yang sama
    terus terulang -- ini masalah desain (mengharuskan user ingat sesuatu
    yang seharusnya bisa otomatis), bukan masalah user lupa.

    Kalau ada beberapa file audio di folder, pakai yang pertama ketemu
    (urutan alfabetis) dan kasih tahu lewat print supaya tidak jadi
    'silent surprise' kalau ternyata bukan yang dimaksud.
    """
    audio_extensions = (".mp3", ".wav", ".ogg", ".m4a")
    candidates = sorted(
        f for f in os.listdir(SCRIPT_DIR)
        if f.lower().endswith(audio_extensions)
    )
    if not candidates:
        return None
    if len(candidates) > 1:
        print(f"[INFO] Ditemukan {len(candidates)} file audio di folder: "
              f"{candidates}. Memakai '{candidates[0]}'. "
              f"Kalau mau yang lain, jalankan: python main.py <nama_file>")
    return os.path.join(SCRIPT_DIR, candidates[0])
MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")
BLUR_KSIZE = (35, 35)  # kernel gaussian blur, harus ganjil


def detect_actual_format(path):
    """
    Cek header untuk identifikasi format ASLI file, bukan cuma bilang
    'bukan MP3 valid'. Kasus nyata yang memicu ini: file di-download dari
    converter online, isinya M4A/MP4 container tapi diberi ekstensi .mp3
    -- player umum (VLC dkk) tetap bisa mainkan karena mereka sniff
    konten, tapi SDL_mixer/pygame menolak karena memang bukan MP3.
    """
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
        print(f"[WARNING] File sound tidak ditemukan: {sound_path}\n"
              f"          Program tetap jalan tapi suara tidak akan diputar.")
        return None

    if not looks_like_valid_mp3(sound_path):
        actual_format = detect_actual_format(sound_path)
        if actual_format and actual_format != "unknown":
            print(f"[WARNING] File {sound_path} sebenarnya berformat "
                  f"'{actual_format}', bukan MP3 -- cuma diberi ekstensi .mp3.\n"
                  f"          Ini kenapa bisa diputar di VLC/media player biasa "
                  f"(mereka sniff konten asli) tapi ditolak pygame/SDL_mixer "
                  f"(strict soal format).\n"
                  f"          Fix: convert ke MP3 asli, contoh pakai ffmpeg:\n"
                  f"          ffmpeg -i \"{sound_path}\" -acodec libmp3lame output.mp3\n"
                  f"          Program tetap jalan tapi suara tidak akan diputar.")
        else:
            print(f"[WARNING] File ditemukan di {sound_path} tapi headernya "
                  f"tidak terlihat seperti MP3 valid, dan formatnya tidak "
                  f"terdeteksi sebagai format audio umum lainnya.\n"
                  f"          Coba putar file ini di media player biasa dulu.\n"
                  f"          Program tetap jalan tapi suara tidak akan diputar.")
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

    # File model .task asli ukurannya beberapa MB (bukan beberapa KB).
    # Ini bukan validasi format lengkap, tapi cukup untuk menangkap kasus
    # umum: file gagal download dan yang tersimpan cuma halaman error HTML
    # kecil (persis yang terjadi saat saya sendiri coba download dari
    # sandbox dan kena blokir -- hasilnya file 109 byte, bukan model asli).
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
    """
    Jari 'extended' jika ujung jari (tip) lebih jauh dari wrist
    dibanding sendi tengah jari (pip). Jarak euclidean koordinat
    normalized (x, y) -- cukup untuk 4 jari (index/middle/ring/pinky)
    yang gerakannya fleksi lurus dari MCP ke arah wrist.

    TIDAK BERLAKU untuk thumb -- lihat is_thumb_folded().
    """
    wrist = landmarks[wrist_idx]
    tip = landmarks[tip_idx]
    pip = landmarks[pip_idx]

    dist_tip = ((tip.x - wrist.x) ** 2 + (tip.y - wrist.y) ** 2) ** 0.5
    dist_pip = ((pip.x - wrist.x) ** 2 + (pip.y - wrist.y) ** 2) ** 0.5

    return dist_tip > dist_pip


def is_thumb_folded(landmarks):
    """
    Thumb TIDAK bisa dites dengan formula jarak-ke-wrist seperti 4 jari
    lain. Alasan anatomis: thumb bergerak lewat carpometacarpal joint
    (oposisi/abduksi), bukan fleksi lurus MCP->wrist seperti jari lain.
    Akibatnya thumb yang folded ke telapak tangan justru TIDAK otomatis
    lebih dekat ke wrist -- bug ini terbukti nyata: thumb folded di foto
    pengujian terbaca 'UP' saat masih pakai formula jarak-ke-wrist.

    Pendekatan yang benar: bandingkan posisi thumb tip (4) terhadap
    index MCP (5, pangkal jari telunjuk). Thumb folded ke telapak akan
    mendekat ke index_mcp; thumb extended ke samping akan menjauh.
    """
    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]
    index_mcp = landmarks[5]

    dist_tip = ((thumb_tip.x - index_mcp.x) ** 2 + (thumb_tip.y - index_mcp.y) ** 2) ** 0.5
    dist_ip = ((thumb_ip.x - index_mcp.x) ** 2 + (thumb_ip.y - index_mcp.y) ** 2) ** 0.5

    return dist_tip < dist_ip


def is_peace_sign(hand_landmarks):
    """
    hand_landmarks di sini adalah List[NormalizedLandmark] untuk SATU tangan
    (elemen dari result.hand_landmarks), bukan objek .landmark seperti API
    lama. Index tetap sama: 0=wrist, 4=thumb_tip, 8=index_tip, 12=middle_tip,
    16=ring_tip, 20=pinky_tip; PIP: 6,10,14,18; index MCP: 5.
    """
    index_up = is_finger_extended(hand_landmarks, 8, 6)
    middle_up = is_finger_extended(hand_landmarks, 12, 10)
    ring_down = not is_finger_extended(hand_landmarks, 16, 14)
    pinky_down = not is_finger_extended(hand_landmarks, 20, 18)
    thumb_down = is_thumb_folded(hand_landmarks)

    return index_up and middle_up and ring_down and pinky_down and thumb_down


def get_finger_states(hand_landmarks):
    """Return dict status tiap jari untuk keperluan debug overlay."""
    return {
        "index": is_finger_extended(hand_landmarks, 8, 6),
        "middle": is_finger_extended(hand_landmarks, 12, 10),
        "ring": is_finger_extended(hand_landmarks, 16, 14),
        "pinky": is_finger_extended(hand_landmarks, 20, 18),
        "thumb": not is_thumb_folded(hand_landmarks),  # tampilkan sbg "UP" jika TIDAK folded, konsisten dgn jari lain
    }


def draw_landmarks(frame, hand_landmarks, w, h):
    """Gambar titik landmark sederhana (tanpa util drawing bawaan lama,
    karena mp.solutions.drawing_utils juga sudah tidak ada)."""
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

    # --- Hysteresis/debounce state ---
    # Alasan ini perlu: is_peace_sign() dievaluasi independen tiap frame
    # (RunningMode.IMAGE, tanpa temporal smoothing bawaan mediapipe).
    # Tangan yang goyang sedikit / noise landmark bisa membuat hasil
    # flip True->False->True dalam 1-2 frame walau gesture fisik user
    # tidak berubah. Debounce versi lama (bandingkan cuma ke frame
    # sebelumnya) TIDAK cukup untuk kasus ini -- dari sudut pandang kode,
    # gesture memang "berhenti lalu mulai lagi", padahal itu jitter
    # deteksi, bukan aksi baru dari user. Ini akar masalah "sound
    # bergema/replay berkali-kali" yang dilaporkan.
    #
    # Fix: butuh N frame KONSISTEN berturut-turut sebelum state RESMI
    # berubah (baik ON maupun OFF). Sound hanya trigger saat state resmi
    # pindah dari OFF ke ON -- selama tangan masih dianggap "ON" secara
    # resmi (termasuk kalau sempat flicker OFF tapi belum sampai N frame),
    # sound TIDAK retrigger.
    CONSISTENCY_FRAMES = 5  # ~0.15-0.2 detik di 30fps, cukup filter jitter tanpa terasa lag
    raw_streak = 0
    raw_streak_value = False
    gesture_state = False       # state resmi setelah smoothing (dipakai utk blur+sound)
    gesture_state_prev = False  # state resmi di frame sebelumnya (utk deteksi transisi)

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

            # Overlay debug (status UP/DOWN tiap jari) sengaja TIDAK
            # ditampilkan default -- video harus bersih untuk yang nonton
            # kamera. Tapi logikanya tidak dihapus total dari kode, karena
            # ini satu2nya cara cepat diagnosa kalau gesture salah baca lagi
            # di kondisi tangan/cahaya berbeda nanti. Aktifkan sementara
            # dengan set environment variable:
            #   Windows (PowerShell): $env:GESTURE_DEBUG="1"; python main.py
            #   Windows (cmd):        set GESTURE_DEBUG=1 && python main.py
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

            # Update streak: berapa frame berturut-turut raw_detected sama
            if raw_detected == raw_streak_value:
                raw_streak += 1
            else:
                raw_streak_value = raw_detected
                raw_streak = 1

            # State resmi cuma ikut berubah kalau streak-nya sudah cukup panjang
            if raw_streak >= CONSISTENCY_FRAMES:
                gesture_state = raw_streak_value

            if gesture_state:
                frame = cv2.GaussianBlur(frame, BLUR_KSIZE, 0)
                cv2.putText(frame, "Sok ganteng njir", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # Sound trigger: play sekali tepat saat state RESMI baru pindah
            # dari False ke True. Stop sekali tepat saat state RESMI baru
            # pindah dari True ke False (tangan turun = sinyal berhenti,
            # sesuai requirement: "jika jari belum turun maka belum stop").
            #
            # PENTING: tanpa baris stop() ini, sound.play() akan main sampai
            # habis durasi filenya sendiri, TIDAK PEDULI tangan sudah turun
            # atau belum -- itu perilaku default pygame, bukan bug deteksi.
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