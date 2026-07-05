# ANN-Based Combined Cycle Power Plant Energy Output Prediction
**Deep Learning Regression Project using PyTorch**

---

## 📖 Overview
This project develops an **Artificial Neural Network (ANN)** to predict the net hourly **Electrical Energy Output (PE)** of a Combined Cycle Power Plant using environmental data. The model is built from scratch using **PyTorch**, optimized via the **Adam optimizer**, and evaluated using the **Mean Squared Error (MSE)** loss function.

---

## 🎯 Problem Statement
The goal is to accurately predict the plant's electrical power output (PE) based on four ambient environmental parameters:
* **Ambient Temperature (AT)**
* **Exhaust Vacuum (V)**
* **Ambient Pressure (AP)**
* **Relative Humidity (RH)**

---

## 📂 Dataset Specification
**Filename:** `powerplant_data.csv`  

### Input Features

| Feature | Abbreviation | Metric Unit | Description |
| :--- | :---: | :---: | :--- |
| **Ambient Temperature** | AT | °C | Range: 1.81°C to 37.11°C |
| **Exhaust Vacuum** | V | cm Hg | Range: 25.36 to 81.56 cm Hg |
| **Ambient Pressure** | AP | mbar | Range: 992.89 to 1033.30 mbar |
| **Relative Humidity** | RH | % | Range: 25.56% to 100.16% |

### Target Variable

| Target | Abbreviation | Metric Unit | Description |
| :--- | :---: | :---: | :--- |
| **Electrical Energy Output** | PE | MW | Net hourly electrical energy output |

---

## 🛠 Technologies Used
* **Deep Learning Framework:** PyTorch
* **Data Processing:** Pandas, NumPy
* **Machine Learning Tools:** Scikit-learn
* **Data Visualization:** Matplotlib

---

## ⚙️ Model Architecture
The network is a fully connected Multi-Layer Perceptron (MLP) structured as follows:

```text
[Input: 4 Features] ──> [Hidden Layer 1: 6 Neurons + ReLU] ──> [Hidden Layer 2: 6 Neurons + ReLU] ──> [Output: 1 Neuron]
```

* **Hidden Layer 1:** 6 neurons with Rectified Linear Unit (ReLU) activation
* **Hidden Layer 2:** 6 neurons with Rectified Linear Unit (ReLU) activation
* **Output Layer:** 1 neuron with a linear activation function for continuous value regression

### Training Hyperparameters
* **Loss Function:** Mean Squared Error (`nn.MSELoss()`)
* **Optimizer:** Adam Optimizer
* **Learning Rate:** 0.01
* **Total Epochs:** 100
* **Batch Size:** 32

---

## 🔄 Project Workflow
1. **Data Ingestion:** Load `powerplant_data.csv` using Pandas.
2. **Preprocessing:** Split data into features (X) and target (y).
3. **Data Splitting:** Partition dataset into an 80% training set and a 20% testing set.
4. **Feature Scaling:** Apply `StandardScaler` to normalize environmental inputs.
5. **Tensor Conversion:** Convert NumPy arrays into PyTorch floating-point tensors.
6. **Data Pipeline:** Create PyTorch `TensorDataset` and `DataLoader` for mini-batch processing.
7. **Model Initialization:** Instantiate the custom PyTorch ANN class.
8. **Optimization Loop:** Train over 100 epochs, updating weights via backpropagation.
9. **Checkpointing:** Track validation loss and save the highest-performing model weights.
10. **Evaluation:** Calculate final MSE and R² scores on unseen test data.
11. **Visualization:** Plot loss metrics and real vs. predicted regression lines.

---

## 📊 Model Performance
The trained PyTorch model achieved the following performance metrics:

| Evaluation Metric | Notebook Test Value |
| :--- | :---: |
| **Training MSE** | **19.5262** |
| **Testing MSE** | **17.7201** |
| **R² Score** | **0.9381 (93.81%)** |

### Performance Evaluation
* **Error Bounds:** A testing MSE of **17.72** implies that the average prediction deviates from the actual output by roughly ± 4.21 MW (\(\sqrt{17.72}\)).
* **Variance Explanation:** The R² score of **93.81%** proves that the neural network successfully accounts for the vast majority of variance in the plant's power output.

---

## 📈 Included Visualizations
The Jupyter Notebook generates three core performance evaluation plots:
* **Training vs. Validation Loss:** Confirms structural convergence and checks for signs of overfitting.


---

## ▶️ Execution Guide

### 1. Clone the Repository
```bash
git clone https://github.com/Aks64/ANN-regression-minor-project.git
cd ANN-PowerPlant-Prediction
```

### 2. Environment Setup & Dependency Installation
```bash
pip install torch pandas numpy matplotlib scikit-learn notebook
```

### 3. Launching the Project
```bash
jupyter notebook ANN_regressor.ipynb
```

---

## 📁 Project Directory Structure
```text
ANN-PowerPlant-Prediction/
│
├── ANN_regressor.ipynb    # Monolithic Jupyter Notebook containing the full pipeline
├── powerplant_data.csv    # Source environmental dataset
├── best_model.pt          # Serialized weights of the trained PyTorch model
├── README.md              # Project documentation and specifications
└── requirements.txt       # Environment dependency manifest
```

---

## 🚀 Planned Enhancements
* **Regularization Strategies:** Implement Dropout and Batch Normalization layers to reduce training variance.
* **Optimization:** Integrate an automated Hyperparameter Tuning framework (e.g., Optuna) for optimal layer sizing.
* **Validation Rigour:** Move from a single train-test split to K-Fold Cross-Validation.
* **Model Benchmarking:** Contrast neural network performance against gradient-boosted trees (XGBoost, LightGBM).
* **Production Deployment:** Wrap the final `.pt` model file inside a Streamlit web application.

---

### 👨‍💻 Author
**Aman Singh**  
Electronics and Communication Engineering (ECE)  
*Minor Project – Artificial Intelligence & Deep Learning*  

### 📜 License
This repository is open-source and developed strictly for educational and academic research purposes.
