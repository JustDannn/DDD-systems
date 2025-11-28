import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import mediapipe as mp
from scipy.spatial import distance
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from tqdm import tqdm
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

class DrowsinessDetector:
    """
    Fuzzy-based Drowsiness Detection System
    Features: PERCLOS, Eye Closing Duration, Mouth Opening Time
    """
    
    def __init__(self, ear_threshold=0.21, mar_threshold=0.6, drowsy_threshold=50):
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Thresholds (dapat di-tune)
        self.EAR_THRESHOLD = ear_threshold
        self.MAR_THRESHOLD = mar_threshold
        self.DROWSY_THRESHOLD = drowsy_threshold
        
        # Eye landmarks indices (MediaPipe Face Mesh)
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        
        # Mouth landmarks indices
        self.MOUTH_TOP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
        self.MOUTH_BOTTOM = [146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
        
        # Initialize Fuzzy System
        self.setup_fuzzy_system()
        
    def setup_fuzzy_system(self):
        """Setup Fuzzy Logic System for drowsiness detection"""
        
        # Input variables
        perclos = ctrl.Antecedent(np.arange(0, 101, 1), 'perclos')
        eye_closure = ctrl.Antecedent(np.arange(0, 31, 1), 'eye_closure')
        mouth_opening = ctrl.Antecedent(np.arange(0, 31, 1), 'mouth_opening')
        
        # Output variable
        drowsiness = ctrl.Consequent(np.arange(0, 101, 1), 'drowsiness')
        
        # Membership functions for PERCLOS
        perclos['low'] = fuzz.trimf(perclos.universe, [0, 0, 30])
        perclos['medium'] = fuzz.trimf(perclos.universe, [20, 50, 80])
        perclos['high'] = fuzz.trimf(perclos.universe, [70, 100, 100])
        
        # Membership functions for Eye Closure Duration
        eye_closure['short'] = fuzz.trimf(eye_closure.universe, [0, 0, 10])
        eye_closure['medium'] = fuzz.trimf(eye_closure.universe, [5, 15, 25])
        eye_closure['long'] = fuzz.trimf(eye_closure.universe, [20, 30, 30])
        
        # Membership functions for Mouth Opening
        mouth_opening['small'] = fuzz.trimf(mouth_opening.universe, [0, 0, 10])
        mouth_opening['medium'] = fuzz.trimf(mouth_opening.universe, [5, 15, 25])
        mouth_opening['large'] = fuzz.trimf(mouth_opening.universe, [20, 30, 30])
        
        # Membership functions for Drowsiness Output
        drowsiness['alert'] = fuzz.trimf(drowsiness.universe, [0, 0, 40])
        drowsiness['slightly_drowsy'] = fuzz.trimf(drowsiness.universe, [30, 50, 70])
        drowsiness['drowsy'] = fuzz.trimf(drowsiness.universe, [60, 100, 100])
        
        # Fuzzy Rules
        rule1 = ctrl.Rule(perclos['low'] & eye_closure['short'] & mouth_opening['small'], drowsiness['alert'])
        rule2 = ctrl.Rule(perclos['high'] | eye_closure['long'], drowsiness['drowsy'])
        rule3 = ctrl.Rule(mouth_opening['large'] & perclos['medium'], drowsiness['drowsy'])
        rule4 = ctrl.Rule(perclos['medium'] & eye_closure['medium'], drowsiness['slightly_drowsy'])
        rule5 = ctrl.Rule(perclos['high'] & mouth_opening['large'], drowsiness['drowsy'])
        rule6 = ctrl.Rule(perclos['low'] & mouth_opening['large'], drowsiness['slightly_drowsy'])
        rule7 = ctrl.Rule(eye_closure['long'] & mouth_opening['large'], drowsiness['drowsy'])
        rule8 = ctrl.Rule(perclos['medium'] & eye_closure['short'] & mouth_opening['small'], drowsiness['alert'])
        
        # Control System
        drowsiness_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8])
        self.drowsiness_sim = ctrl.ControlSystemSimulation(drowsiness_ctrl)
    
    def calculate_ear(self, eye_landmarks):
        """Calculate Eye Aspect Ratio"""
        A = distance.euclidean(eye_landmarks[1], eye_landmarks[5])
        B = distance.euclidean(eye_landmarks[2], eye_landmarks[4])
        C = distance.euclidean(eye_landmarks[0], eye_landmarks[3])
        ear = (A + B) / (2.0 * C)
        return ear
    
    def calculate_mar(self, mouth_landmarks):
        """Calculate Mouth Aspect Ratio"""
        A = distance.euclidean(mouth_landmarks[2], mouth_landmarks[10])
        B = distance.euclidean(mouth_landmarks[4], mouth_landmarks[8])
        C = distance.euclidean(mouth_landmarks[0], mouth_landmarks[6])
        mar = (A + B) / (2.0 * C)
        return mar
    
    def extract_features_from_video(self, video_path):
        """Extract features from a video file"""
        cap = cv2.VideoCapture(str(video_path))
        
        ear_values = []
        mar_values = []
        eye_closed_frames = 0
        mouth_open_frames = 0
        total_frames = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            total_frames += 1
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(img_rgb)
            
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                h, w = frame.shape[:2]
                
                # Extract eye landmarks
                left_eye = np.array([[face_landmarks.landmark[i].x * w, 
                                     face_landmarks.landmark[i].y * h] 
                                    for i in self.LEFT_EYE])
                right_eye = np.array([[face_landmarks.landmark[i].x * w, 
                                      face_landmarks.landmark[i].y * h] 
                                     for i in self.RIGHT_EYE])
                
                # Calculate EAR
                left_ear = self.calculate_ear(left_eye)
                right_ear = self.calculate_ear(right_eye)
                ear = (left_ear + right_ear) / 2.0
                ear_values.append(ear)
                
                if ear < self.EAR_THRESHOLD:
                    eye_closed_frames += 1
                
                # Extract mouth landmarks
                mouth_points = []
                for i in self.MOUTH_TOP + self.MOUTH_BOTTOM:
                    mouth_points.append([face_landmarks.landmark[i].x * w,
                                        face_landmarks.landmark[i].y * h])
                mouth_points = np.array(mouth_points)
                
                # Calculate MAR
                mar = self.calculate_mar(mouth_points)
                mar_values.append(mar)
                
                if mar > self.MAR_THRESHOLD:
                    mouth_open_frames += 1
        
        cap.release()
        
        if len(ear_values) == 0:
            return None
        
        # Calculate features
        perclos = (eye_closed_frames / len(ear_values)) * 100
        eye_closing_duration = eye_closed_frames
        mouth_opening_time = mouth_open_frames
        
        return {
            'perclos': perclos,
            'eye_closure': eye_closing_duration,
            'mouth_opening': mouth_opening_time,
            'avg_ear': np.mean(ear_values),
            'avg_mar': np.mean(mar_values)
        }
    
    def extract_features_from_sequence(self, sequence_path):
        """Extract features from a sequence of 30 frames"""
        frames_path = sorted(list(Path(sequence_path).glob("*.jpg")))
        
        if len(frames_path) == 0:
            frames_path = sorted(list(Path(sequence_path).glob("*.png")))
        
        ear_values = []
        mar_values = []
        eye_closed_frames = 0
        mouth_open_frames = 0
        
        for frame_path in frames_path:
            img = cv2.imread(str(frame_path))
            if img is None:
                continue
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(img_rgb)
            
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                h, w = img.shape[:2]
                
                # Extract eye landmarks
                left_eye = np.array([[face_landmarks.landmark[i].x * w, 
                                     face_landmarks.landmark[i].y * h] 
                                    for i in self.LEFT_EYE])
                right_eye = np.array([[face_landmarks.landmark[i].x * w, 
                                      face_landmarks.landmark[i].y * h] 
                                     for i in self.RIGHT_EYE])
                
                # Calculate EAR
                left_ear = self.calculate_ear(left_eye)
                right_ear = self.calculate_ear(right_eye)
                ear = (left_ear + right_ear) / 2.0
                ear_values.append(ear)
                
                if ear < self.EAR_THRESHOLD:
                    eye_closed_frames += 1
                
                # Extract mouth landmarks
                mouth_points = []
                for i in self.MOUTH_TOP + self.MOUTH_BOTTOM:
                    mouth_points.append([face_landmarks.landmark[i].x * w,
                                        face_landmarks.landmark[i].y * h])
                mouth_points = np.array(mouth_points)
                
                # Calculate MAR
                mar = self.calculate_mar(mouth_points)
                mar_values.append(mar)
                
                if mar > self.MAR_THRESHOLD:
                    mouth_open_frames += 1
        
        if len(ear_values) == 0:
            return None
        
        # Calculate features
        total_frames = len(ear_values)
        perclos = (eye_closed_frames / total_frames) * 100
        eye_closing_duration = eye_closed_frames
        mouth_opening_time = mouth_open_frames
        
        return {
            'perclos': perclos,
            'eye_closure': eye_closing_duration,
            'mouth_opening': mouth_opening_time
        }
    
    def predict_drowsiness(self, features):
        """Predict drowsiness using fuzzy system"""
        if features is None:
            return 0
        
        try:
            self.drowsiness_sim.input['perclos'] = np.clip(features['perclos'], 0, 100)
            self.drowsiness_sim.input['eye_closure'] = np.clip(features['eye_closure'], 0, 30)
            self.drowsiness_sim.input['mouth_opening'] = np.clip(features['mouth_opening'], 0, 30)
            
            self.drowsiness_sim.compute()
            drowsiness_score = self.drowsiness_sim.output['drowsiness']
            
            return 1 if drowsiness_score > self.DROWSY_THRESHOLD else 0
            
        except Exception as e:
            print(f"Error in fuzzy inference: {e}")
            return 0
    
    def analyze_training_data(self, train_path, sample_size=50):
        """Analyze training data to understand feature distributions"""
        train_path = Path(train_path)
        
        drowsy_data = []
        non_drowsy_data = []
        
        print("Analyzing drowsiness videos...")
        drowsy_videos = list((train_path / "drowsiness").rglob("*.mp4"))[:sample_size]
        for video_path in tqdm(drowsy_videos):
            features = self.extract_features_from_video(video_path)
            if features:
                features['label'] = 1
                drowsy_data.append(features)
        
        print("\nAnalyzing non-drowsiness videos...")
        non_drowsy_videos = list((train_path / "non-drowsiness").rglob("*.mp4"))[:sample_size]
        for video_path in tqdm(non_drowsy_videos):
            features = self.extract_features_from_video(video_path)
            if features:
                features['label'] = 0
                non_drowsy_data.append(features)
        
        df = pd.DataFrame(drowsy_data + non_drowsy_data)
        
        # Plot distributions
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # PERCLOS
        axes[0, 0].hist(df[df['label']==0]['perclos'], alpha=0.5, label='Non-Drowsy', bins=20)
        axes[0, 0].hist(df[df['label']==1]['perclos'], alpha=0.5, label='Drowsy', bins=20)
        axes[0, 0].set_xlabel('PERCLOS (%)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()
        axes[0, 0].set_title('PERCLOS Distribution')
        
        # Eye Closure Duration
        axes[0, 1].hist(df[df['label']==0]['eye_closure'], alpha=0.5, label='Non-Drowsy', bins=20)
        axes[0, 1].hist(df[df['label']==1]['eye_closure'], alpha=0.5, label='Drowsy', bins=20)
        axes[0, 1].set_xlabel('Eye Closure Duration (frames)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].set_title('Eye Closure Duration Distribution')
        
        # Mouth Opening Time
        axes[1, 0].hist(df[df['label']==0]['mouth_opening'], alpha=0.5, label='Non-Drowsy', bins=20)
        axes[1, 0].hist(df[df['label']==1]['mouth_opening'], alpha=0.5, label='Drowsy', bins=20)
        axes[1, 0].set_xlabel('Mouth Opening Time (frames)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        axes[1, 0].set_title('Mouth Opening Time Distribution')
        
        # Average EAR
        axes[1, 1].hist(df[df['label']==0]['avg_ear'], alpha=0.5, label='Non-Drowsy', bins=20)
        axes[1, 1].hist(df[df['label']==1]['avg_ear'], alpha=0.5, label='Drowsy', bins=20)
        axes[1, 1].set_xlabel('Average EAR')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        axes[1, 1].set_title('Average EAR Distribution')
        
        plt.tight_layout()
        plt.savefig('training_data_analysis.png', dpi=300)
        print("\nAnalysis plot saved as 'training_data_analysis.png'")
        
        # Print statistics
        print("\n" + "="*60)
        print("FEATURE STATISTICS")
        print("="*60)
        print("\nDrowsy samples:")
        print(df[df['label']==1][['perclos', 'eye_closure', 'mouth_opening', 'avg_ear']].describe())
        print("\nNon-Drowsy samples:")
        print(df[df['label']==0][['perclos', 'eye_closure', 'mouth_opening', 'avg_ear']].describe())
        
        return df
    
    def process_test_dataset(self, test_path, output_csv='submission.csv'):
        """Process test dataset and generate submission file"""
        test_sequences = sorted(list(Path(test_path).glob("test_seq_*")))
        
        results = []
        
        print("Processing test sequences...")
        for seq_path in tqdm(test_sequences):
            seq_id = seq_path.name
            
            # Extract features
            features = self.extract_features_from_sequence(seq_path)
            
            # Predict
            label = self.predict_drowsiness(features)
            
            results.append({
                'id': seq_id,
                'label': label
            })
        
        # Create submission DataFrame
        submission_df = pd.DataFrame(results)
        submission_df.to_csv(output_csv, index=False)
        
        print(f"\n" + "="*60)
        print("SUBMISSION SUMMARY")
        print("="*60)
        print(f"Submission file: {output_csv}")
        print(f"Total sequences: {len(results)}")
        print(f"Drowsy predictions: {sum(submission_df['label'] == 1)} ({sum(submission_df['label'] == 1)/len(results)*100:.1f}%)")
        print(f"Alert predictions: {sum(submission_df['label'] == 0)} ({sum(submission_df['label'] == 0)/len(results)*100:.1f}%)")
        
        return submission_df


# Main execution
if __name__ == "__main__":
    print("="*60)
    print("DROWSINESS DETECTION SYSTEM - Data Slayer 3.0")
    print("="*60)
    
    # Initialize detector
    detector = DrowsinessDetector(
        ear_threshold=0.21,
        mar_threshold=0.6,
        drowsy_threshold=50
    )
    
    # Option 1: Analyze training data (RECOMMENDED FIRST)
    print("\n[1] Analyzing training data...")
    print("This will help you understand the data and tune thresholds")
    analyze = input("Do you want to analyze training data? (y/n): ").lower()
    
    if analyze == 'y':
        df_analysis = detector.analyze_training_data(
            train_path="train",
            sample_size=30  # Adjust sample size
        )
        
        print("\nBased on analysis, you may want to adjust:")
        print("- EAR_THRESHOLD (current: 0.21)")
        print("- MAR_THRESHOLD (current: 0.6)")
        print("- DROWSY_THRESHOLD (current: 50)")
        
        tune = input("\nDo you want to retune and continue? (y/n): ").lower()
        if tune == 'y':
            ear_t = float(input("Enter new EAR_THRESHOLD (default 0.21): ") or 0.21)
            mar_t = float(input("Enter new MAR_THRESHOLD (default 0.6): ") or 0.6)
            drowsy_t = float(input("Enter new DROWSY_THRESHOLD (default 50): ") or 50)
            
            detector = DrowsinessDetector(
                ear_threshold=ear_t,
                mar_threshold=mar_t,
                drowsy_threshold=drowsy_t
            )
    
    # Option 2: Process test dataset
    print("\n[2] Processing test dataset...")
    process = input("Do you want to process test data and create submission? (y/n): ").lower()
    
    if process == 'y':
        submission = detector.process_test_dataset(
            test_path="test",
            output_csv="submission.csv"
        )
        
        print("\n✓ Done! Check 'submission.csv' for results.")
    
    print("\n" + "="*60)
    print("Process completed!")
    print("="*60)