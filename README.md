# 🦺 Safety-Compilance-Monitoring-System

An AI-powered construction site safety monitoring system using YOLO, ByteTrack and Computer Vision.

## 🚀 Project Overview

Safety-Compilance-Monitoring-System automatically detects construction workers and their Personal Protective Equipment (PPE), identifies missing safety equipment, tracks workers across video frames and generates safety analytics.

## ✨ Features

- Helmet detection
- Safety vest detection
- Missing PPE identification
- Worker tracking using ByteTrack
- Worker-wise PPE association
- Safety compliance analytics
- Processed video playback
- CSV safety reports
- Streamlit web dashboard

## 🛠️ Technology Stack

- Python
- YOLO
- Ultralytics
- OpenCV
- ByteTrack
- Streamlit
- Pandas

## 📁 Project Structure

```text
PPE-Safety-Detector/
├── app.py
├── models/
│   └── best.pt
├── src/
├── videos/
├── requirements.txt
└── README.md
```

## ⚙️ Installation

```bash
git clone https://github.com/YOUR_USERNAME/PPE-Safety-Detector.git

cd PPE-Safety-Detector

pip install -r requirements.txt
```

## ▶️ Run Locally

```bash
streamlit run app.py
```

## 🌐 Live Demo

https://safety-compilance-monitoring-system-mkkv3ukhaebuyxazpdrtpb.streamlit.app/

## 📊 Project Status

Core object detection, worker tracking, PPE association, safety analytics and Streamlit dashboard implemented.

## ⚠️ Limitations

Detection accuracy depends on video quality, camera angle, lighting, occlusion and model performance. Results should be verified before being used for real workplace safety decisions.

## 👨‍💻 Author

Arshan Rahman

GitHub: https://github.com/YOUR_USERNAME

