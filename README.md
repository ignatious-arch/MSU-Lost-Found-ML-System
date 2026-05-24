# MSU Smart Lost & Found Management System

A machine learning-powered web application that automatically matches 
lost and found items at Midlands State University using a hybrid 
NLP and Computer Vision approach.

## Features
- Hybrid ML matching (SBERT + MobileNetV2) — 99% accuracy
- Real-time email notifications
- Automatic colour-aware matching with penalty mechanism
- Role-based access control
- Evidence-based ownership verification
- Admin dashboard with full student details

## Tech Stack
- Python 3.10, Flask, MySQL
- Sentence-BERT (all-MiniLM-L6-v2)
- MobileNetV2 (TensorFlow)
- OpenCV, scikit-learn, pandas, numpy

## Results
| Metric | Score |
|--------|-------|
| Overall Accuracy | 99% |
| Category Accuracy | 94.4% |
| F1-Score | 0.99 |
| False Positives | 0 |

## Setup
```bash
pip install -r requirements.txt
python src/web_app/app.py
```

## Project Structure
MSU_Lost_Found_ML_System/
├── data/          # Dataset and processed features
├── models/        # Trained hybrid model
├── notebooks/     # Jupyter notebooks
├── src/           # Source code
│   └── web_app/   # Flask application
├── reports/       # Evaluation results and figures
└── config/        # Configuration files
## Authors
- R245109P
- R246418Z  
- R243160J
- R246771C

Midlands State University — Bachelor of Commerce Honours in 
Data Science and Informatics