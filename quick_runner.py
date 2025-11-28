"""
Quick Runner Script untuk Data Slayer 3.0
Jalankan script ini untuk cepat generate submission
"""

import sys
from pathlib import Path

# Import detector class (pastikan file utama bernama drowsiness_detector.py)
try:
    from drowsiness_detector import DrowsinessDetector
except ImportError:
    print("ERROR: File drowsiness_detector.py tidak ditemukan!")
    print("Pastikan Anda save kode utama sebagai 'drowsiness_detector.py'")
    sys.exit(1)

def main():
    print("="*70)
    print(" QUICK RUNNER - DROWSINESS DETECTION SYSTEM ".center(70))
    print("="*70)
    
    # Check if test folder exists
    if not Path("test").exists():
        print("\n❌ ERROR: Folder 'test' tidak ditemukan!")
        print("Pastikan Anda menjalankan script di root directory (tempat folder test berada)")
        sys.exit(1)
    
    # Count test sequences
    test_sequences = list(Path("test").glob("test_seq_*"))
    print(f"\n✓ Found {len(test_sequences)} test sequences")
    
    # Menu
    print("\n" + "-"*70)
    print("PILIH MODE:")
    print("-"*70)
    print("[1] QUICK RUN - Langsung generate submission (Default settings)")
    print("[2] ANALYZE FIRST - Analisis training data dulu, baru generate")
    print("[3] CUSTOM - Set custom thresholds")
    print("-"*70)
    
    choice = input("\nPilih mode (1/2/3) [default: 1]: ").strip() or "1"
    
    if choice == "1":
        # Quick run with default settings
        print("\n🚀 QUICK RUN MODE")
        print("Using default thresholds:")
        print("  - EAR Threshold: 0.21")
        print("  - MAR Threshold: 0.6")
        print("  - Drowsy Threshold: 50")
        
        detector = DrowsinessDetector(
            ear_threshold=0.21,
            mar_threshold=0.6,
            drowsy_threshold=50
        )
        
        print("\n" + "="*70)
        submission = detector.process_test_dataset(
            test_path="test",
            output_csv="submission.csv"
        )
        print("="*70)
        print("\n✅ DONE! File 'submission.csv' berhasil dibuat!")
        print("\nPreview submission:")
        print(submission.head(10))
        
    elif choice == "2":
        # Analyze first
        print("\n🔍 ANALYZE MODE")
        
        if not Path("train").exists():
            print("\n❌ ERROR: Folder 'train' tidak ditemukan!")
            print("Mode ini membutuhkan data training untuk analisis")
            sys.exit(1)
        
        sample_size = input("\nBerapa sample yang ingin dianalisis per class? [default: 30]: ").strip()
        sample_size = int(sample_size) if sample_size else 30
        
        detector = DrowsinessDetector()
        
        print("\n" + "="*70)
        df_analysis = detector.analyze_training_data(
            train_path="train",
            sample_size=sample_size
        )
        print("="*70)
        
        print("\n📊 Analisis selesai! Lihat 'training_data_analysis.png' untuk visualisasi")
        
        # Suggest thresholds based on analysis
        drowsy_ear = df_analysis[df_analysis['label']==1]['avg_ear'].mean()
        non_drowsy_ear = df_analysis[df_analysis['label']==0]['avg_ear'].mean()
        suggested_ear = (drowsy_ear + non_drowsy_ear) / 2
        
        print(f"\n💡 SUGGESTED THRESHOLDS:")
        print(f"  - EAR Threshold: {suggested_ear:.3f}")
        print(f"  - MAR Threshold: 0.6 (default)")
        print(f"  - Drowsy Threshold: 50 (default)")
        
        cont = input("\nLanjut generate submission dengan threshold default? (y/n): ").lower()
        
        if cont == 'y':
            print("\n" + "="*70)
            submission = detector.process_test_dataset(
                test_path="test",
                output_csv="submission.csv"
            )
            print("="*70)
            print("\n✅ DONE! File 'submission.csv' berhasil dibuat!")
        
    elif choice == "3":
        # Custom thresholds
        print("\n⚙️  CUSTOM MODE")
        print("\nMasukkan threshold custom (tekan Enter untuk default):")
        
        ear_t = input("  EAR Threshold [0.21]: ").strip()
        mar_t = input("  MAR Threshold [0.6]: ").strip()
        drowsy_t = input("  Drowsy Threshold [50]: ").strip()
        
        ear_t = float(ear_t) if ear_t else 0.21
        mar_t = float(mar_t) if mar_t else 0.6
        drowsy_t = float(drowsy_t) if drowsy_t else 50
        
        print(f"\n✓ Using custom thresholds:")
        print(f"  - EAR: {ear_t}")
        print(f"  - MAR: {mar_t}")
        print(f"  - Drowsy: {drowsy_t}")
        
        detector = DrowsinessDetector(
            ear_threshold=ear_t,
            mar_threshold=mar_t,
            drowsy_threshold=drowsy_t
        )
        
        print("\n" + "="*70)
        submission = detector.process_test_dataset(
            test_path="test",
            output_csv="submission.csv"
        )
        print("="*70)
        print("\n✅ DONE! File 'submission.csv' berhasil dibuat!")
    
    else:
        print("\n❌ Pilihan tidak valid!")
        sys.exit(1)
    
    print("\n" + "="*70)
    print(" PROCESS COMPLETED! ".center(70))
    print("="*70)
    print("\n📁 Output files:")
    print("  - submission.csv")
    if choice == "2":
        print("  - training_data_analysis.png")
    print("\n🚀 Ready untuk di-submit ke kompetisi!")

if __name__ == "__main__":
    main()