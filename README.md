# End-to-End Multi-Class Classification with ANN

![Python](https://img.shields.io/badge/Python-3.x-blue?style=flat-square&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat-square&logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?style=flat-square&logo=keras)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

## Project Overview

This project provides a fully functional end-to-end Artificial Neural Network (ANN) pipeline for multi-class classification. It covers the entire machine-learning workflow: synthetic data generation, preprocessing, model architecture, training, optimization, and evaluation.

The model is trained with advanced methods such as Early Stopping, Dropout, and Model Checkpointing, achieving around 96% accuracy.

## Key Features

    Dynamic Data Generation: Creates balanced or imbalanced synthetic datasets using sklearn.make_classification.

    Optimized Architecture: Deep neural network with Dropout to prevent overfitting.

    Training Callbacks: EarlyStopping and ModelCheckpoint included.

    Comprehensive Evaluation: Precision, Recall, F1-Score, and Confusion Matrix.

    Visualization: Automatically generates training/validation loss and accuracy plots.

## Installation & Setup

It is recommended to use a virtual environment.

### 1. Clone the repository

```bash 
git clone https://github.com/YesilayMustafa/ANN-Classification-Project.git cd ANN-Classification-Project 
```

### 2. Install dependencies

```bash 
pip install -r requirements.txt 
```

## Usage

### 1. Generate Data (Optional)

The training script generates/loads data automatically, but you can inspect the data creation logic here: 

```bash 
python veri_olustur.py 
```

### 2. Train the Model

This script trains the model, evaluates it, and saves the best weights into models/en_iyi_model.keras. 

```bash 
python model_egit.py 
```

## Results

![Confusion Matrix](assets/confusion_matrix.png)

The model demonstrates high classification performance across all classes.

![Training Performance](assets/egitim_grafikleri.png)

Loss and Accuracy curves showing the training progress.

## Documentation

The project includes a detailed Technical Report explaining the model architecture, hyperparameter choices, and theoretical background.

## Developer

Mustafa Yeşilay