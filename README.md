# Customer Feedback Analyzer

An AI-powered Customer Feedback Analyzer that uses Natural Language Processing (NLP) and Artificial Neural Networks (ANN) to automatically analyze customer feedback and predict sentiment, complaint type, and priority.

## Project Overview

Customer feedback contains valuable information about customer satisfaction and business problems. Manually analyzing large amounts of feedback can be time-consuming.

This project automates the process by allowing users to enter feedback and receive three predictions:

- **Sentiment Analysis:** Identifies whether the feedback is Positive, Negative, or Neutral.
- **Complaint Classification:** Predicts the category of the customer's complaint.
- **Priority Detection:** Determines the priority level of the feedback.

## Key Features

- Automated customer feedback analysis.
- Text preprocessing using NLP.
- Exploratory Data Analysis (EDA).
- Artificial Neural Network (ANN) model.
- Multi-output classification.
- Model evaluation and hyperparameter tuning.
- Prediction confidence scores.
- Interactive web interface.
- Flask-based backend integration.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas & NumPy | Data processing |
| Matplotlib & Seaborn | Data visualization |
| NLTK | Text preprocessing |
| Scikit-learn | Label encoding and evaluation |
| TensorFlow / Keras | ANN model development |
| Flask | Backend development |
| HTML, CSS, JavaScript | Frontend development |
| Git & GitHub | Version control |

## Model Architecture

The project uses a multi-output Artificial Neural Network (ANN).

**Workflow:**

1. Customer enters feedback.
2. Text preprocessing is performed.
3. Text is converted into numerical representations using TextVectorization.
4. Embedding layer extracts text representations.
5. Dense layers learn patterns from feedback.
6. Three output layers generate predictions.

**Output Layers:**
- Sentiment
- Complaint Type
- Priority

## Project Structure

```text
Customer-Feedback-Analyzer/
│
├── dataset.csv
├── train.py
├── app.py
├── models/
│   ├── feedback_model.keras
│   ├── sentiment_encoder.pkl
│   ├── complaint_encoder.pkl
│   └── priority_encoder.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── script.js
│
├── EDA/
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Customer-Feedback-Analyzer.git
```

### 2. Navigate to Project Directory

```bash
cd Customer-Feedback-Analyzer
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk tensorflow flask joblib
```

### 5. Train the Model

If model files are not already included:

```bash
python train.py
```

### 6. Run the Flask Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

## Example Prediction

**Input Feedback:**

```text
My order was delivered late and the product was damaged.
```

**Expected Output Format:**

| Prediction | Result |
|---|---|
| Sentiment | Negative |
| Complaint Type | Delivery / Product Issue |
| Priority | High |

*Example output only. Actual predictions depend on the trained model.*

## Future Improvements

- Improve prediction accuracy with larger datasets.
- Add more complaint categories.
- Deploy the application online.
- Add a customer feedback analytics dashboard.
- Support multilingual customer feedback.

## Author

**Yogesh**

AI/ML & Python Developer

GitHub: https://github.com/Yogesh-pr-git

---

⭐ If you find this project useful, consider giving it a star!
