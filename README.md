# 💪 AI Bicep Curl Form Corrector  
### Real-time MoveNet Pose Estimation + sklearn KNN Posture Classification

This project tracks bicep curls in real-time using **MoveNet Lightning** for pose estimation and a **custom-trained KNN classifier** to detect correct vs incorrect posture.

It works using a webcam and provides:
- ✔ Live angle calculation  
- ✔ Automatic repetition counting  
- ✔ Posture classification (Correct / Incorrect)  
- ✔ Real-time skeleton overlay for right arm  
- ✔ Trained sklearn model (KNN) for form correction  
- ✔ Supports **Windows** and **Apple Silicon (M1/M2/M3)**  

---

# 📁 Folder Structure

ML_project/
│
├── bicep_model/
│   ├── keras_tuner_dir/
│   │   └── ... (tuner logs and experiments)
│   │
│   ├── model/
│   │   ├── all_sklearn.pkl
│   │   ├── input_scaler.pkl
│   │   └── KNN_model.pkl
│   │
│   ├── 1.data.py
│   ├── 2.train_models.py
│   ├── 3.detect.py
│   ├── 4.eval.py
│   │
│   ├── movenet_lightning.tflite
│   ├── train.csv
│   └── test.csv
│
├── README.md               ← rename README.md.txt → README.md
├── requirements_macos_silicon.txt
└── requirements_win.txt

---

# 📥 Installation

Follow the steps below to set up the project on **Windows** or **Apple Silicon (M1/M2/M3) macOS**.

---

## 🔧 1. Clone or Download the Project

```bash
git clone https://github.com/<your-username>/ML_project.git
cd ML_project
```

If you downloaded the ZIP file, simply unzip and open the folder.

---

## 📦 2. Create a Virtual Environment (Recommended)

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### macOS (Apple Silicon)
```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 🧩 3. Install Dependencies

Choose the correct requirements file based on your OS.

### 🟦 Windows
```bash
pip install -r requirements_win.txt
```

### 🟩 macOS (Apple Silicon: M1/M2/M3)
```bash
pip install -r requirements_macos_silicon.txt
```

---

## ✔ 4. Verify Installation

```bash
python -c "import tensorflow as tf; print(tf.__version__)"
```

Expected output:

```
2.13.0
```

---

## ▶️ 5. Run Real-Time Detection

Make sure your webcam is connected, then run:

```bash
python bicep_model/3.detect.py
```

This will:

- Open webcam  
- Draw right-arm skeleton  
- Measure elbow angle  
- Count bicep curl repetitions  
- Classify posture using your trained KNN model  

---

## 🧪 6. (Optional) Train Machine Learning Models

```bash
python bicep_model/2.train_models.py
```

This will:

- Train all sklearn models (KNN, SVM, RF, etc.)  
- Evaluate each model  
- Save:
  - `input_scaler.pkl`
  - `all_sklearn.pkl`
  - `KNN_model.pkl` (best model)

---

## 📊 7. (Optional) Evaluate Model Performance

```bash
python bicep_model/4.eval.py
```

Generates:

- Accuracy, Precision, Recall, F1  
- ROC Curve  
- Confusion Matrix  
- `evaluation.csv`  

---

## 📸 Screenshots

```
![Live Detection](images/live_detection.png)
![Posture Feedback](images/posture_feedback.png)
![Training Results](images/model_results.png)
```

---
## 📄 License

This project is released under the MIT License.  
You are free to use, modify, and distribute it.

---

## 🙌 Credits

Developed by **Tanu Ved Shakya** & **Jasreet Kaur* 
Pose Model: MoveNet Lightning (Google)  
Machine Learning: scikit-learn  
