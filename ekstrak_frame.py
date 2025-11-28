import cv2
import os
import glob
import numpy as np

def extract_all_frames(video_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa membuka video: {video_path}")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"  Total frames: {total}, FPS: {fps:.2f}")

    if total <= 0:
        print(f"[WARNING] Total frame tidak terbaca untuk {video_path}")
        cap.release()
        return

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        try:
            frame = cv2.resize(frame, (224, 224))
            
            name = f"frame_{frame_count:05d}.jpg"
            cv2.imwrite(os.path.join(out_dir, name), frame)
            frame_count += 1
        except Exception as e:
            print(f"[ERROR] Gagal memproses frame {frame_count} di {video_path}: {e}")
            break

    cap.release()
    print(f"  Berhasil ekstrak {frame_count} frames")

def convert_all_train(input_base="train", output_base="train_frames"):

    if not os.path.exists(input_base):
        print(f"[ERROR] Folder input '{input_base}' tidak ditemukan!")
        return

    classes = ["drowsiness", "non-drowsiness"]

    for cls in classes:
        subject_pattern = os.path.join(input_base, cls, "subject_*")
        subjects = sorted(glob.glob(subject_pattern))
        
        if not subjects:
            print(f"[WARNING] Tidak ada folder subject ditemukan di {subject_pattern}")
            continue

        for subject in subjects:
            videos = sorted(glob.glob(os.path.join(subject, "*.mp4")))
            
            for vid in videos:
                vid_name = os.path.basename(vid).replace(".mp4", "")
                
                out_dir = os.path.join(output_base, cls,
                                       os.path.basename(subject),
                                       vid_name)
                
                print(f"Processing: {vid} -> {out_dir}")
                extract_all_frames(vid, out_dir)

if __name__ == "__main__":
    convert_all_train()