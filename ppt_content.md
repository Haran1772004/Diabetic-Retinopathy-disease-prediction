# SMARTHEALTH: Federated Learning for Diabetic Retinopathy Diagnosis

## 1. Abstract
Diabetic Retinopathy (DR) is a leading cause of blindness worldwide. Traditional deep learning approaches require centralizing sensitive medical data, posing significant privacy risks. This project proposes **SMARTHEALTH**, a privacy-preserving healthcare framework that utilizes **Federated Learning (FL)** to train a robust diagnostic model across multi-institutional data silos without actually sharing patient images. By employing **EfficientNetB0** as the backbone and **Flower** as the orchestration framework, the system achieves high diagnostic accuracy while ensuring data sovereignty. **Differential Privacy (DP)** is further integrated by adding Gaussian noise to model weights to prevent reverse-engineering of patient data, fulfilling strict medical privacy regulations like HIPAA and GDPR.

## 2. Introduction
*   **Background:** High prevalence of diabetes leads to microvascular damage in the retina.
*   **Motivation:** Early detection is crucial, but expert screening is expensive and data sharing between hospitals is restricted by laws.
*   **Objective:** To build a decentralized AI system that learns from multiple "virtual hospitals" to detect 5 grades of DR (0: No DR to 4: Proliferative DR).
*   **Core Concept:** "Bring the Code to the Data, not the Data to the Code."

## 3. Literature Survey
*   **Traditional CNNs:** Previous works (e.g., APTOS 2019 winners) used centralized ResNet/VGG models. High accuracy but zero privacy.
*   **Medical Data Silos:** Studies show that 80% of healthcare data is "trapped" in silos due to compliance issues.
*   **Federated Learning (McMahan et al.):** Introduced FedAvg, proving that decentralized model aggregation can match centralized performance.
*   **Privacy-Utility Trade-off:** Recent research highlights the need for Differential Privacy to stop "Membership Inference Attacks" in medical AI.

## 4. Existing System
*   **Architecture:** Centralized Model Training.
*   **Data Flow:** All hospital retinal images uploaded to a central Cloud Server.
*   **Drawbacks:**
    1.  **Security Risk:** Single point of failure if the central server is breached.
    2.  **Privacy Violation:** Direct exposure of Patient Protected Health Information (PHI).
    3.  **Governance:** Difficult to get multi-state hospital consent for data transfer.

## 5. Proposed System
*   **Architecture:** Decentralized Federated Learning.
*   **Mechanics:**
    1.  A global model is initialized on the server.
    2.  Model weights are sent to local "Hospitals" (Clients).
    3.  Hospitals train locally on their own private datasets.
    4.  Only updated weights (not data) are sent back to the server.
    5.  Server aggregates weights using **FedAvg** and redistributes the improved model.
*   **Advantages:** Zero data leakage, legally compliant (GDPR/HIPAA), and collaborative learning.

## 6. Technologies Used
*   **Deep Learning:** TensorFlow 2.15, Keras.
*   **Model Backbone:** EfficientNetB0 (Transfer Learning).
*   **FL Framework:** Flower (flwr.dev).
*   **Frontend:** Streamlit (Web App for Diagnosis).
*   **Privacy:** Differential Privacy (Gaussian Noise Injection).
*   **Programming:** Python 3.10+.
*   **Environment:** WSL (Windows Subsystem for Linux).

## 7. Architecture Diagram
```mermaid
graph TD
    subgraph "Central Server"
        S[FL Server: Flower]
        G[Global Model]
        A[FedAvg Aggregator]
    end

    subgraph "Hospital A (Silo 1)"
        C1[FL Client 1]
        D1[(Private Retinal Data 1)]
        M1[Local Update + DP Noise]
    end

    subgraph "Hospital B (Silo 2)"
        C2[FL Client 2]
        D2[(Private Retinal Data 2)]
        M2[Local Update + DP Noise]
    end

    G -->|Broadcast Weights| C1
    G -->|Broadcast Weights| C2
    C1 -->|Train| D1
    C2 -->|Train| D2
    M1 -->|Secure Weight Upload| A
    M2 -->|Secure Weight Upload| A
    A -->|Update| G
    G -.->|Export| ST[Streamlit Diagnostics App]
```

## 8. Module Details
1.  **Data Preprocessing Module:** Normalization, CLAHE augmentation, and resizing (224x224) for fundus images.
2.  **Federated Server Module:** Manages communication rounds, samples clients, and performs weight aggregation.
3.  **Local Training Module (Clients):** Executes local SGD, performs validation, and adds Differential Privacy noise.
4.  **Differential Privacy Module:** Adds calculated Gaussian noise to weight deltas to mask individual data contributions.
5.  **Diagnostic Web Interface:** A Streamlit portal allowing doctors to upload fundus images and receive real-time DR grade classification using the final global model.

## 9. Conclusion
The **SMARTHEALTH** project successfully demonstrates that high-performance AI for diabetic retinopathy can be developed without compromising patient privacy. By leveraging **Federated Learning** and **Differential Privacy**, we bridged the gap between medical data governance and AI innovation. The resulting global model demonstrates robust generalization across diverse data silos, providing a scalable blueprint for future decentralized medical diagnostic systems.
