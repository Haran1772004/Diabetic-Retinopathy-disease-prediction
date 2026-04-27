 👁️ SMARTHEALTH: Federated Learning for Diabetic Retinopathy

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Flower](https://img.shields.io/badge/Flower-1.5.0-EB9F1C?style=for-the-badge&logo=flower&logoColor=white)](https://flwr.dev/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40.1-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

**SMARTHEALTH** is a privacy-preserving healthcare framework that utilizes **Federated Learning (FL)** to train a robust diagnostic model for **Diabetic Retinopathy (DR)** across multi-institutional data silos without sharing sensitive patient images.

---

## 🚀 Overview

Diabetic Retinopathy is a leading cause of blindness. While AI can help in early detection, medical data is often "trapped" in hospital silos due to strict privacy regulations (HIPAA, GDPR). 

**SMARTHEALTH** solves this by:
- **Bringing the Code to the Data:** Training happens locally at each hospital.
- **Secure Aggregation:** Only model weights are shared with a central server.
- **Differential Privacy:** Adding Gaussian noise to weights to prevent reverse-engineering of patient data.

## 🏗️ Architecture

The system consists of a central **Flower Server** and multiple **Virtual Hospital Clients**.

```mermaid
graph TD
    subgraph "Central Server (Cloud)"
        S[FL Server: Flower]
        G[Global Model]
        A[FedAvg Aggregator]
    end

    subgraph "Hospital A (Local Silo)"
        C1[FL Client 1]
        D1[(Private Data 1)]
        M1[Local Update + DP Noise]
    end

    subgraph "Hospital B (Local Silo)"
        C2[FL Client 2]
        D2[(Private Data 2)]
        M2[Local Update + DP Noise]
    end

    G -->|Broadcast Weights| C1
    G -->|Broadcast Weights| C2
    C1 -->|Train| D1
    C2 -->|Train| D2
    M1 -->|Secure Upload| A
    M2 -->|Secure Upload| A
    A -->|Global Update| G
    G -.->|Inference| ST[Streamlit Diagnostics App]
```

## ✨ Key Features

- **Decentralized Training:** Powered by **Flower (flwr)** for seamless multi-client orchestration.
- **State-of-the-art Backbone:** Uses **EfficientNetB0** with Transfer Learning for high-accuracy DR grading (0-4).
- **Privacy First:** Implements **Differential Privacy (DP)** using Gaussian Noise injection on weight updates.
- **Clinical Dashboard:** A professional **Streamlit** interface for doctors with:
    - Secure login system.
    - Patient information management.
    - Real-time DR prediction and probability visualization.
    - **Downloadable PDF Diagnostic Reports**.
- **Data Fairness:** Automated data partitioning with class balancing (Stratified Split).

## 🛠️ Technical Stack

- **Frameworks:** TensorFlow 2.18.0, Keras
- **FL Engine:** Flower 1.5.0
- **Frontend:** Streamlit
- **Image Processing:** OpenCV, PIL
- **Report Generation:** fpdf2
- **Environment:** WSL (Windows Subsystem for Linux) / Linux

## 📂 Project Structure

```text
SMARTHEALTH/
├── app.py              # Streamlit Web Application (Frontend)
├── server.py           # Federated Learning Server (Aggregation)
├── client.py           # Federated Learning Client (Local Training)
├── model.py            # CNN Architecture (EfficientNetB0)
├── data_split.py       # Data partitioning script for hospitals
├── client_data/        # Local data silos (Hospital 1, 2, 3...)
├── saved_models/       # Storage for final aggregated global model
└── requirements.txt    # Project dependencies
```

## 🚦 Getting Started

### 1. Installation
Ensure you have **Python 3.12+** installed. It is recommended to use a virtual environment.

```bash
# Clone the repository
git clone https://github.com/yourusername/SMARTHEALTH.git
cd SMARTHEALTH

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation
Split the dataset (e.g., APTOS 2019) into hospital silos:
```bash
python data_split.py
```

### 3. Running Federated Learning
Open multiple terminals (or use tmux/screen):

**Terminal 1 (Server):**
```bash
python server.py
```

**Terminals 2, 3, 4 (Clients):** Run for each hospital (ID 1 to 5):
```bash
python client.py --hospital_id 1
python client.py --hospital_id 2
python client.py --hospital_id 3
```

### 4. Launching the Diagnostics App
Once training is complete and `global_model.h5` is saved in `saved_models/`:
```bash
streamlit run app.py
```

## 📝 Disclaimer
This project is for **academic and demonstration purposes only**. It is not a certified medical device. The predictions should not be used as the sole basis for clinical decisions. Always consult a qualified medical professional.

---
*Developed by the Major Project Team.*
