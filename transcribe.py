import os
import sys
from pathlib import Path

venv_base = Path(sys.executable).parent.parent
for dll_dir in (
    venv_base / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin",
    venv_base / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin",
):
    if dll_dir.exists():
        os.add_dll_directory(str(dll_dir))
        os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel
from tqdm import tqdm

INPUT_DIR = Path("videos")
OUTPUT_DIR = Path("transcripts")
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_ID = r"E:\whisper\models\large-v3"

print("Загружаю полную модель large-v3 на GPU...")
model = WhisperModel(MODEL_ID, device="cuda", compute_type="float16")

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".mp3", ".wav", ".m4a"}
files = sorted(f for f in INPUT_DIR.iterdir() if f.suffix.lower() in VIDEO_EXTS)

for video_path in files:
    txt_path = OUTPUT_DIR / f"{video_path.stem}.txt"
    if txt_path.exists():
        print(f"Пропускаю (уже готово): {video_path.name}")
        continue

    print(f"Расшифровываю: {video_path.name}...")
    segments, info = model.transcribe(
        str(video_path),
        language="ru",
        beam_size=8,
        patience=1.2,
        temperature=(0.0, 0.2, 0.4, 0.6),
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.2,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=250)
        #initial_prompt=INITIAL_PROMPT,
    )

    total_seconds = round(info.duration, 1)
    lines = []

    with tqdm(
        total=total_seconds,
        unit="с",
        desc=video_path.name[:35],
        bar_format="{l_bar}{bar}| {n:.1f}/{total:.1f}с [{elapsed}<{remaining}]",
    ) as pbar:
        for seg in segments:
            text = seg.text.strip()
            if text:
                lines.append(text)

            target = min(round(seg.end, 1), total_seconds)
            if target > pbar.n:
                pbar.update(target - pbar.n)

        if pbar.n < total_seconds:
            pbar.update(total_seconds - pbar.n)

    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Сохранено: {txt_path}\n")