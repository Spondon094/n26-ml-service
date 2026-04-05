# 🚀 N26 ML Service

> Production-ready ML API for predicting future income and expenses 
> of N26 bank users — built with FastAPI and Docker.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688?logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## 📌 Overview

This service wraps two trained ML models into a REST API:

| Target | Model | Test MAE | Test R² |
|---|---|---|---|
| 💚 Total Income | Random Forest | 218.6 EUR | 0.367 |
| ❤️ Total Expenses | Gradient Boosting | 233.4 EUR | 0.435 |

Models trained on 408,546 transactions from 10,000 N26 users.

---

## 📂 Project Structure
n26-ml-service/
├── app/
│   └── main.py
├── model/
│   ├── model_income.pkl
│   └── model_expenses.pkl
├── Dockerfile
├── requirements.txt
└── README.md

---

## ⚡ Quick Start — Docker

docker build -t n26-ml-service .
docker run -p 8000:8000 n26-ml-service

Then visit:

http://127.0.0.1:8000/docs

---

## ⚡ Quick Start — Local

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload

---

## 🔌 API Endpoints

### GET /
Health check — returns service status

### POST /predict
Accepts user transaction and demographic features.
Returns predicted total income and expenses in EUR.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| 🐍 Language | Python 3.11 |
| ⚡ API Framework | FastAPI |
| 🚀 Server | Uvicorn |
| 🤖 ML Models | Scikit-learn Pipelines |
| 🐳 Container | Docker |
| 📦 Model Serialisation | Joblib |

---

## 🗺️ Roadmap

- [x] FastAPI prediction endpoint
- [x] Docker containerisation
- [x] GitHub repository
- [ ] MLflow experiment tracking
- [ ] AWS ECS deployment
- [ ] CI/CD pipeline

📓 Training pipeline: [machine-learning-projects]
(https://github.com/Spondon094/machine-learning-projects)
