# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import re
import random
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 2. BASIC SETTINGS
# ============================================================

# Make results reproducible
random.seed(42)
torch.manual_seed(42)

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# ============================================================
# 3. LOAD DATASET
# ============================================================

# Make sure the CSV is in the same folder as this Python file
df = pd.read_csv("100_Unique_QA_Dataset.csv")

# Keep only the required columns
df = df[["question", "answer"]]

# Remove missing values
df = df.dropna()

# Convert everything to string
df["question"] = df["question"].astype(str)
df["answer"] = df["answer"].astype(str)

print("Number of examples:", len(df))
print(df.head())


# ============================================================
# 4. SIMPLE TEXT TOKENIZATION
# ============================================================

def tokenize(text):
    """
    Convert a sentence into simple lowercase tokens.
    """

    text = text.lower()

    # Keep punctuation as separate tokens
    text = re.sub(r"([?.!,])", r" \1", text)

    return text.split()


# Example
print("\nExample tokens:")
print(tokenize("What is the capital of France?"))


# ============================================================
# 5. CREATE VOCABULARY
# ============================================================

# Special tokens
PAD = "<PAD>"
SOS = "<SOS>"
EOS = "<EOS>"
UNK = "<UNK>"


def build_vocab(sentences):

    vocab = {
        PAD: 0,
        SOS: 1,
        EOS: 2,
        UNK: 3
    }

    for sentence in sentences:

        for word in tokenize(sentence):

            if word not in vocab:
                vocab[word] = len(vocab)

    return vocab


# Create separate vocabularies
question_vocab = build_vocab(df["question"])
answer_vocab = build_vocab(df["answer"])

print("\nQuestion vocabulary:", len(question_vocab))
print("Answer vocabulary:", len(answer_vocab))


# Reverse vocabulary
question_idx_to_word = {
    value: key for key, value in question_vocab.items()
}

answer_idx_to_word = {
    value: key for key, value in answer_vocab.items()
}


# ============================================================
# 6. CONVERT TEXT INTO NUMBERS
# ============================================================

def encode_text(text, vocab):

    tokens = tokenize(text)

    numbers = []

    for word in tokens:

        if word in vocab:
            numbers.append(vocab[word])
        else:
            numbers.append(vocab[UNK])

    return numbers


def encode_answer(text):

    # Add SOS at the beginning
    # and EOS at the end

    return (
        [answer_vocab[SOS]]
        + encode_text(text, answer_vocab)
        + [answer_vocab[EOS]]
    )


# ============================================================
# 7. TRAIN / TEST SPLIT
# ============================================================

data = list(
    zip(
        df["question"],
        df["answer"]
    )
)

random.shuffle(data)

split = int(0.8 * len(data))

train_data = data[:split]
test_data = data[split:]

print("\nTraining examples:", len(train_data))
print("Testing examples:", len(test_data))


# ============================================================
# 8. PYTORCH DATASET
# ============================================================

class QADataset(Dataset):

    def __init__(self, data):

        self.data = data

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        question, answer = self.data[index]

        question = encode_text(
            question,
            question_vocab
        )

        answer = encode_answer(answer)

        return (
            torch.tensor(question, dtype=torch.long),
            torch.tensor(answer, dtype=torch.long)
        )


# ============================================================
# 9. PADDING BATCHES
# ============================================================

def collate_batch(batch):

    questions, answers = zip(*batch)

    questions = nn.utils.rnn.pad_sequence(
        questions,
        batch_first=True,
        padding_value=question_vocab[PAD]
    )

    answers = nn.utils.rnn.pad_sequence(
        answers,
        batch_first=True,
        padding_value=answer_vocab[PAD]
    )

    return questions, answers


# Create dataset
train_dataset = QADataset(train_data)
test_dataset = QADataset(test_data)


# Create DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=collate_batch
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    collate_fn=collate_batch
)


# ============================================================
# 10. SIMPLE ENCODER
# ============================================================

class Encoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_size,
        hidden_size
    ):

        super().__init__()

        # Convert word IDs into vectors
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_size,
            padding_idx=question_vocab[PAD]
        )

        # LSTM reads the question
        self.lstm = nn.LSTM(
            embedding_size,
            hidden_size,
            batch_first=True
        )

    def forward(self, question):

        embedded = self.embedding(question)

        _, (hidden, cell) = self.lstm(
            embedded
        )

        return hidden, cell


# ============================================================
# 11. SIMPLE DECODER
# ============================================================

class Decoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_size,
        hidden_size
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_size,
            padding_idx=answer_vocab[PAD]
        )

        self.lstm = nn.LSTM(
            embedding_size,
            hidden_size,
            batch_first=True
        )

        # Convert hidden state into word probabilities
        self.fc = nn.Linear(
            hidden_size,
            vocab_size
        )

    def forward(
        self,
        word,
        hidden,
        cell
    ):

        word = word.unsqueeze(1)

        embedded = self.embedding(word)

        output, (hidden, cell) = self.lstm(
            embedded,
            (hidden, cell)
        )

        output = self.fc(
            output.squeeze(1)
        )

        return output, hidden, cell


# ============================================================
# 12. COMBINE ENCODER AND DECODER
# ============================================================

class QA_Model(nn.Module):

    def __init__(
        self,
        encoder,
        decoder
    ):

        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        questions,
        answers
    ):

        batch_size = questions.size(0)

        answer_length = answers.size(1)

        answer_vocab_size = len(answer_vocab)

        # Store decoder predictions
        outputs = torch.zeros(
            batch_size,
            answer_length,
            answer_vocab_size
        ).to(device)

        # Encode question
        hidden, cell = self.encoder(
            questions
        )

        # First input to decoder = SOS
        word = answers[:, 0]

        # Generate answer one word at a time
        for i in range(1, answer_length):

            output, hidden, cell = self.decoder(
                word,
                hidden,
                cell
            )

            outputs[:, i] = output

            # During training, use actual answer word
            word = answers[:, i]

        return outputs


# ============================================================
# 13. CREATE MODEL
# ============================================================

embedding_size = 64
hidden_size = 128

encoder = Encoder(
    len(question_vocab),
    embedding_size,
    hidden_size
)

decoder = Decoder(
    len(answer_vocab),
    embedding_size,
    hidden_size
)

model = QA_Model(
    encoder,
    decoder
).to(device)

print("\nModel created successfully.")


# ============================================================
# 14. LOSS AND OPTIMIZER
# ============================================================

loss_function = nn.CrossEntropyLoss(
    ignore_index=answer_vocab[PAD]
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# ============================================================
# 15. TRAIN THE MODEL
# ============================================================

epochs = 100

print("\nTraining started...\n")

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for questions, answers in train_loader:

        questions = questions.to(device)
        answers = answers.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Generate predictions
        predictions = model(
            questions,
            answers
        )

        # Ignore SOS token
        predictions = predictions[:, 1:]

        actual_answers = answers[:, 1:]

        # Reshape for CrossEntropyLoss
        predictions = predictions.reshape(
            -1,
            len(answer_vocab)
        )

        actual_answers = actual_answers.reshape(-1)

        # Calculate loss
        loss = loss_function(
            predictions,
            actual_answers
        )

        # Backpropagation
        loss.backward()

        # Update model
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Loss: {average_loss:.4f}"
        )


print("\nTraining completed.")


# ============================================================
# 16. FUNCTION TO ANSWER A QUESTION
# ============================================================

def answer_question(question):

    model.eval()

    # Convert question into numbers
    question_numbers = encode_text(
        question,
        question_vocab
    )

    question_tensor = torch.tensor(
        question_numbers,
        dtype=torch.long
    ).unsqueeze(0).to(device)

    # Encode question
    with torch.no_grad():

        hidden, cell = model.encoder(
            question_tensor
        )

    # Start answer with SOS
    word = torch.tensor(
        [answer_vocab[SOS]]
    ).to(device)

    answer_words = []

    # Generate maximum 20 words
    for _ in range(20):

        with torch.no_grad():

            output, hidden, cell = model.decoder(
                word,
                hidden,
                cell
            )

        # Select most likely word
        predicted_word_id = output.argmax(1).item()

        predicted_word = answer_idx_to_word[
            predicted_word_id
        ]

        # Stop when EOS is generated
        if predicted_word == EOS:
            break

        # Ignore special tokens
        if predicted_word not in [
            PAD,
            SOS
        ]:

            answer_words.append(
                predicted_word
            )

        # Use predicted word as next input
        word = torch.tensor(
            [predicted_word_id]
        ).to(device)

    return " ".join(answer_words)


# ============================================================
# 17. TEST THE MODEL
# ============================================================

print("\n")
print("=" * 50)
print("TEST QUESTIONS")
print("=" * 50)

for question, actual_answer in test_data[:10]:

    predicted_answer = answer_question(
        question
    )

    print("\nQuestion:", question)
    print("Actual answer:", actual_answer)
    print("Predicted answer:", predicted_answer)


# ============================================================
# 18. INTERACTIVE QUESTION ANSWERING
# ============================================================

print("\n")
print("=" * 50)
print("RNN QUESTION ANSWERING SYSTEM")
print("Type 'exit' to stop.")
print("=" * 50)

while True:

    question = input("\nQuestion: ")

    if question.lower() == "exit":
        break

    answer = answer_question(question)

    print("Answer:", answer)