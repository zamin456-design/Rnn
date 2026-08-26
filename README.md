# RNN-Based Question Answering System

A simple **Question Answering system built with PyTorch** using a sequence-to-sequence **LSTM Encoder-Decoder** architecture.

The project takes a question as input and generates an answer word-by-word using an LSTM-based neural network.

## Project Overview

This project demonstrates the basic workflow of building an RNN-based Question Answering model:

```text
Question
   ↓
Tokenization
   ↓
Word IDs
   ↓
Embedding
   ↓
Encoder LSTM
   ↓
Hidden + Cell State
   ↓
Decoder LSTM
   ↓
Predicted Answer
```

The project uses a small question-answer dataset stored in:

```text
100_Unique_QA_Dataset.csv
```

> **Note:** Although the dataset filename contains "100", the current dataset contains 90 usable question-answer pairs after cleaning. Because the dataset is small, this project is intended as an educational/portfolio implementation rather than a general-purpose QA system.

## Technologies Used

- Python
- PyTorch
- Pandas
- NumPy
- Regular Expressions
- LSTM / RNN
- Sequence-to-Sequence Learning

## Project Structure

```text
RNN-Question-Answering/
│
├── 100_Unique_QA_Dataset.csv
├── rnn_qa_pytorch.py
├── README.md
└── .gitignore
```

## Model Architecture

The model contains three main neural-network components:

### 1. Embedding Layer

Converts each word ID into a dense numerical vector.

### 2. Encoder LSTM

Reads the complete question and converts it into hidden and cell states.

### 3. Decoder LSTM

Uses the encoder's states to generate the answer one word at a time.

```text
Question
   │
   ▼
Embedding
   │
   ▼
Encoder LSTM
   │
   ▼
Hidden State
   │
   ▼
Decoder LSTM
   │
   ▼
Linear Layer
   │
   ▼
Answer
```

## Dataset

The CSV file contains two columns:

| Column | Description |
|---|---|
| `question` | Input question |
| `answer` | Expected answer |

The dataset is divided into:

- 80% training data
- 20% testing data

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/rnn-question-answering.git
cd rnn-question-answering
```

Create a virtual environment:

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install torch pandas numpy
```

## Running the Project

Make sure the dataset and Python file are in the same directory:

```text
100_Unique_QA_Dataset.csv
rnn_qa_pytorch.py
```

Run:

```bash
python rnn_qa_pytorch.py
```

The model will:

1. Load the dataset.
2. Clean and tokenize the questions and answers.
3. Build vocabularies.
4. Split the dataset into training and testing sets.
5. Train the LSTM encoder-decoder.
6. Display test predictions.
7. Start an interactive Question Answering system.

## Interactive Mode

After training, you can enter questions directly:

```text
==================================================
RNN QUESTION ANSWERING SYSTEM
Type 'exit' to stop.
==================================================

Question: What is the capital of France?
Answer: Paris

Question: ...
Answer: ...

Question: exit
```

## Important Limitations

This project uses a very small dataset. Therefore:

- The model has limited ability to generalize.
- It may perform poorly on questions that are different from the training examples.
- It is not intended to compete with modern Transformer-based QA systems.
- Training an LSTM from scratch on a larger dataset would provide more meaningful results.

The purpose of this project is to demonstrate the fundamentals of:

- Natural Language Processing
- RNN/LSTM networks
- Encoder-decoder architecture
- Word embeddings
- Sequence generation
- PyTorch model training

## Future Improvements

Possible improvements include:

- Add an attention mechanism.
- Use a larger QA dataset.
- Add validation data.
- Add early stopping.
- Add learning-rate scheduling.
- Compare vanilla RNN, GRU, and LSTM.
- Add BLEU or ROUGE evaluation.
- Save and load trained model checkpoints.
- Build a Streamlit web interface.
- Compare the LSTM model with a Transformer-based model.
- Add pretrained word embeddings.

## Learning Outcomes

Through this project, you can understand how to:

1. Prepare text data for an NLP model.
2. Build a vocabulary from text.
3. Convert natural language into numerical sequences.
4. Create a custom PyTorch Dataset.
5. Use DataLoader for batching.
6. Build an LSTM encoder-decoder model.
7. Train a sequence-to-sequence model.
8. Generate answers from a trained model.

## Author

**Your Name**

AI / Machine Learning Engineer

## License

This project is intended for educational and portfolio purposes.
