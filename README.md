# Sentiment Analysis on Twitter Data using LSTM

## Project Overview

This project implements an **end-to-end Natural Language Processing (NLP) pipeline** to perform **sentiment analysis on Twitter data** using a **Long Short-Term Memory (LSTM) deep learning model**.

The model classifies tweets as **Positive or Negative** based on their textual content. The project demonstrates the complete workflow of an NLP system, including **data preprocessing, exploratory data analysis (EDA), model training, evaluation, and deployment through a Streamlit web application**.

This project is built using **Python, TensorFlow/Keras, Scikit-learn, and NLTK**, following a **modular and production-style project structure** suitable for real-world machine learning applications.

---

## Dataset

The project uses the **Sentiment140 dataset**, a widely used benchmark dataset for sentiment analysis.

Dataset characteristics:

* **1.6 million tweets**
* Automatically labeled using emoticons
* Binary sentiment classification

Sentiment labels:

| Label | Meaning  |
| ----- | -------- |
| 0     | Negative |
| 4     | Positive |


---
## NLP Pipeline

The project follows a **complete NLP workflow**:

### 1. Data Loading

The Sentiment140 dataset is loaded from a CSV file containing tweet text and sentiment labels.

### 2. Exploratory Data Analysis (EDA)

EDA is performed to understand the dataset:

* Sentiment distribution
* Tweet length distribution
* Word frequency analysis
* Word clouds for positive and negative tweets

### 3. Text Preprocessing

Text data is cleaned using several NLP techniques:

* Lowercasing
* Removing URLs
* Removing Twitter mentions
* Removing punctuation
* Removing stopwords
* Tokenization
* Lemmatization

---

### 4. Text Vectorization

Text is converted into numerical format using:

* **Keras Tokenizer**
* **Sequence conversion**
* **Padding sequences**

This prepares the data for deep learning models.

---

### 5. Word Embedding

An **Embedding layer** is used to convert words into dense vector representations that capture semantic relationships.

---

## Model Architecture

The sentiment classification model is built using **LSTM (Long Short-Term Memory)** networks, which are well suited for sequence modeling tasks such as text classification.

Model architecture:

```
Embedding Layer
↓
LSTM Layer
↓
Dropout Layer
↓
Dense Layer (Sigmoid)
```

Model configuration:

* Loss Function: `binary_crossentropy`
* Optimizer: `Adam`
* Metric: `Accuracy`

---

## Model Evaluation

The model is evaluated using the following metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

These metrics help evaluate the performance of the classifier on unseen data.

---

## Model Deployment

A **Streamlit web application** is developed to allow users to interact with the trained model.

Users can:

1. Enter a tweet or sentence
2. The text is automatically preprocessed
3. The trained LSTM model predicts the sentiment

Output is displayed as:

* **Positive 🙂**
* **Negative 🙁**

---

## Installation

Clone the repository:

```
git clone https://github.com/yourusername/sentiment-analysis-lstm.git
cd sentiment-analysis-lstm
```

Create a virtual environment:

```
python -m venv venv
```

Activate the environment:

Mac/Linux

```
source venv/bin/activate
```

Windows

```
venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

## Training the Model

Run the training script:

```
python src/train.py
```

This will:

* preprocess the dataset
* train the LSTM model
* save the trained model in the `models/` directory

---

## Running the Streamlit App

Launch the web interface:

```
streamlit run app/streamlit_app.py
```

Then open the browser link provided by Streamlit.

---

## Example Prediction

Input:

```
I absolutely love this product!
```

Output:

```
Positive 🙂
```

---

## Technologies Used

* Python
* TensorFlow / Keras
* Pandas
* NumPy
* Scikit-learn
* NLTK
* Streamlit
* Matplotlib
* Seaborn
* Plotly

---

## Key Learnings

Through this project, the following concepts were explored:

* Natural Language Processing pipelines
* Text preprocessing techniques
* Sequence modeling with LSTM
* Word embeddings
* Model evaluation for NLP tasks
* Building interactive ML applications with Streamlit
* Organizing machine learning projects using modular architecture

---

## Future Improvements

Potential enhancements for the project:

* Use **Bidirectional LSTM**
* Incorporate **pretrained embeddings (GloVe / Word2Vec)**
* Compare with **traditional ML models**
* Implement **transformer-based models (BERT)**

---

