import torch

import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import os
import time

# --- Configuration ---
TRAINING = True  # Set to True to train the model, False to skip.
NUM_EPOCHS = 20  # Number of times to iterate through the dataset during training.
SEED_TEXT = "The"  # The starting text for generation
GENERATE_LENGTH = 100  # Number of characters to generate
TEMPERATURE = 0.5  # Controls randomness in generation. Higher is more random.
# Build a path to the model file in the same directory as the script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "simple_rnn_model.pth")
LOG_PATH = os.path.join(SCRIPT_DIR, "training_log.txt")
DATA_PATH = os.path.join(SCRIPT_DIR, "english_dataset")  # Path to the training data file or directory

# --- Device Configuration ---
# Set the device to a GPU if available (CUDA for NVIDIA, MPS for Apple Silicon), otherwise CPU.
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using GPU: Apple Metal (MPS)")
else:
    device = torch.device("cpu")
    print("Using CPU")
print("Note: For AMD GPUs, a ROCm-enabled PyTorch build is required for GPU acceleration.")

# Example: Simple character-level RNN for English text

class SimpleTextRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super(SimpleTextRNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out

# --- Data Preprocessing and Batching ---

def load_text_from_path(path):
    """
    Loads text content from a given path, which can be a file or a directory.
    If the path is a directory, it recursively finds and concatenates all .txt files.
    Returns the text content or None on failure.
    """
    if not os.path.exists(path):
        return None

    if os.path.isdir(path):
        print(f"Scanning directory '{path}' for .txt files...")
        all_text = []
        for root, _, files in os.walk(path):
            for filename in files:
                if filename.endswith(".txt"):
                    filepath = os.path.join(root, filename)
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            all_text.append(f.read())
                            print(f"  - Loaded {filepath}")
                    except Exception as e:
                        print(f"  - Warning: Could not read file {filepath}. Error: {e}")
        
        if not all_text:
            print(f"Warning: No .txt files found in directory '{path}'.")
            return ""
        
        return "\n".join(all_text)

    elif os.path.isfile(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"FATAL: Could not read file {path}. Error: {e}")
            return None

def build_vocab(text):
    """
    Builds character-to-index and index-to-character mappings from a given text.
    """
    chars = sorted(list(set(text)))
    char_to_idx = {char: idx for idx, char in enumerate(chars)}
    idx_to_char = {idx: char for idx, char in enumerate(chars)}
    return char_to_idx, idx_to_char

def text_to_sequences(text, char_to_idx, seq_length):
    """
    Converts text into sequences of input-target pairs for character-level prediction.
    Each input sequence is `seq_length` characters long, and the target is the
    next `seq_length` characters.
    """
    encoded_text = [char_to_idx[char] for char in text]
    
    input_sequences = []
    target_sequences = []

    # Create input-target pairs: input is a sequence, target is the next sequence
    # For next character prediction, we shift the target by one character.
    # Example: if text is "hello", seq_length=3
    # input: "hel" -> [h_idx, e_idx, l_idx]
    # target: "ell" -> [e_idx, l_idx, l_idx]
    # The model will predict the next character for each position in the input.
    # The last output of the RNN (corresponding to the last char of input)
    # will predict the first char of the target.
    # However, the current model's forward only takes the last hidden state for prediction.
    # So, we'll simplify: input is seq_length chars, target is the *single* next char.
    # The model's fc layer takes `out[:, -1, :]` which is the hidden state for the last char.
    # So, the target should be the single character *after* the input sequence.

    for i in range(len(encoded_text) - seq_length):
        input_seq = encoded_text[i : i + seq_length]
        target_char = encoded_text[i + seq_length] # The single next character
        input_sequences.append(input_seq)
        target_sequences.append(target_char)
        
    return torch.tensor(input_sequences, dtype=torch.long), torch.tensor(target_sequences, dtype=torch.long)

class TextDataset(Dataset):
    """
    A PyTorch Dataset for character-level text sequences.
    """
    def __init__(self, input_sequences, target_sequences):
        self.input_sequences = input_sequences
        self.target_sequences = target_sequences

    def __len__(self):
        return len(self.input_sequences)

    def __getitem__(self, idx):
        return self.input_sequences[idx], self.target_sequences[idx]

def generate_text(model, char_to_idx, idx_to_char, seed_text, sequence_length, num_chars_to_generate, temperature=1.0):
    """
    Generates text using the trained RNN model.

    Args:
        model (nn.Module): The trained SimpleTextRNN model.
        char_to_idx (dict): Character to index mapping.
        idx_to_char (dict): Index to character mapping.
        seed_text (str): The initial text to start generation from.
        sequence_length (int): The length of input sequences the model expects.
        num_chars_to_generate (int): The total number of characters to generate.
        temperature (float): Controls the randomness of predictions. Higher = more random, lower = more deterministic.

    Returns:
        str: The generated text.
    """
    model.eval() # Ensure model is in evaluation mode
    generated_text = list(seed_text)

    # Prepare the initial input sequence from the seed text
    current_sequence_chars = seed_text[-sequence_length:]
    current_sequence_indices = [char_to_idx.get(char, 0) for char in current_sequence_chars]

    with torch.no_grad(): # No need to calculate gradients during inference
        for _ in range(num_chars_to_generate):
            # Convert current sequence to tensor and add batch dimension
            input_tensor = torch.tensor(current_sequence_indices, dtype=torch.long).unsqueeze(0).to(device)

            # Get model prediction
            output = model(input_tensor)
            
            # Apply temperature and softmax to get probabilities
            probabilities = torch.softmax(output / temperature, dim=-1)
            
            # Sample the next character index
            predicted_idx = torch.multinomial(probabilities, 1).item()
            
            # Update sequence and generated text
            generated_text.append(idx_to_char[predicted_idx])
            current_sequence_indices = current_sequence_indices[1:] + [predicted_idx] # Shift window

    return "".join(generated_text)

# --- Data Loading and Preprocessing ---

# 1. Prepare your text data by loading it from a file
print(f"Attempting to load data from: {DATA_PATH}")
corpus_text = load_text_from_path(DATA_PATH)

if corpus_text is None:
    print(f"Warning: Data path not found at '{DATA_PATH}'.")
    dummy_text = "This is a sample dataset. Create .txt files in the data directory and fill them with your training text."
    try:
        # Create a dummy directory and a placeholder file
        os.makedirs(DATA_PATH, exist_ok=True)
        dummy_filepath = os.path.join(DATA_PATH, "placeholder.txt")
        with open(dummy_filepath, 'w', encoding='utf-8') as f:
            f.write(dummy_text)
        print(f"A dummy directory '{os.path.basename(DATA_PATH)}' with a placeholder.txt file has been created.")
        corpus_text = dummy_text
    except IOError as e:
        print(f"FATAL: Could not create dummy data structure. Error: {e}")
        corpus_text = ""  # Set to empty to trigger exit

if not corpus_text.strip():
    print("Exiting: No data to train on. Please add .txt files to your data directory.")
    exit()

# --- Model, Vocabulary, and Hyperparameter Setup ---

# Hyperparameters
sequence_length = 10 # Length of input sequences for the RNN
embed_dim = 32
hidden_dim = 64

model = None
checkpoint = None

if os.path.exists(MODEL_PATH):
    try:
        print(f"Found existing checkpoint at '{MODEL_PATH}'. Loading model and vocabulary.")
        checkpoint = torch.load(MODEL_PATH)
        
        vocab_size = checkpoint['vocab_size']
        char_to_idx = checkpoint['char_to_idx']
        idx_to_char = checkpoint['idx_to_char']
        sequence_length = checkpoint.get('sequence_length', sequence_length)
        embed_dim = checkpoint.get('embed_dim', embed_dim)
        hidden_dim = checkpoint.get('hidden_dim', hidden_dim)
        
        model = SimpleTextRNN(vocab_size, embed_dim, hidden_dim, vocab_size)
        model.load_state_dict(checkpoint['model_state_dict']) # Load weights first
        model.to(device) # Then move the entire model to the selected device
        print(f"Loaded vocabulary size: {vocab_size}")
    except (KeyError, TypeError):
        print("Warning: Could not load checkpoint. It might be an old format (state_dict only).")
        print("Starting with a new model. The old model file will be overwritten on completion.")
        model = None # Reset to ensure new model is created

if model is None:
    print("No valid checkpoint found. Building vocabulary from data and initializing new model.")
    char_to_idx, idx_to_char = build_vocab(corpus_text)
    vocab_size = len(char_to_idx)
    model = SimpleTextRNN(vocab_size, embed_dim, hidden_dim, vocab_size).to(device)
    print(f"New vocabulary size: {vocab_size}")

# --- Dataset and DataLoader Preparation ---

input_data, target_data = text_to_sequences(corpus_text, char_to_idx, sequence_length)
print(f"Number of sequences: {len(input_data)}")

# Example loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. Use DataLoader to batch your data
batch_size = 64
dataset = TextDataset(input_data, target_data)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
print(f"Number of batches: {len(dataloader)}")

# --- Main Execution Block ---

if TRAINING:
    # Training loop
    print("\nStarting training...")
    model.train() # Ensure model is in training mode

    training_stats = []
    total_training_start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        epoch_start_time = time.time()
        total_loss = 0
        for input_batch, target_batch in dataloader:
            # Move data batches to the selected device (GPU/CPU) for computation
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)
            optimizer.zero_grad()
            output = model(input_batch)
            loss = criterion(output, target_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        avg_loss = total_loss / len(dataloader)

        stats = {
            "epoch": epoch + 1,
            "loss": avg_loss,
            "duration_s": epoch_duration
        }
        training_stats.append(stats)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {avg_loss:.4f}, Duration: {epoch_duration:.2f}s")

    total_training_duration = time.time() - total_training_start_time
    print(f"\nTraining complete in {total_training_duration:.2f}s.")

    # Write training statistics to a log file
    try:
        with open(LOG_PATH, 'w', encoding='utf-8') as f:
            f.write("--- Training Summary ---\n")
            f.write(f"Total Training Time: {total_training_duration:.2f}s\n")
            f.write(f"Number of Epochs: {NUM_EPOCHS}\n")
            f.write(f"Batch Size: {batch_size}\n")
            f.write(f"Vocabulary Size: {vocab_size}\n")
            f.write(f"Average Epoch Time: {total_training_duration / NUM_EPOCHS:.2f}s\n\n")
            f.write("--- Epoch Details (CSV) ---\n")
            f.write("Epoch,Loss,Duration (s)\n")
            for stats in training_stats:
                f.write(f"{stats['epoch']},{stats['loss']:.4f},{stats['duration_s']:.2f}\n")
        print(f"Training log saved to {LOG_PATH}")
    except IOError as e:
        print(f"Error: Could not write training log to {LOG_PATH}. Reason: {e}")

    # Save the model checkpoint
    checkpoint_data = {
        'model_state_dict': model.state_dict(),
        'vocab_size': vocab_size,
        'char_to_idx': char_to_idx,
        'idx_to_char': idx_to_char,
        'sequence_length': sequence_length,
        'embed_dim': embed_dim,
        'hidden_dim': hidden_dim,
    }
    torch.save(checkpoint_data, MODEL_PATH)
    print(f"Model checkpoint saved to {MODEL_PATH}")
else:
    print("\nTRAINING is set to False. Attempting to load a pre-trained model.")
    if checkpoint is None: # Check if a checkpoint was loaded at the start
        print(f"Error: Model file not found at '{MODEL_PATH}'.")
        print("Please run the script with TRAINING = True to train and save a model first.")
    else:
        model.eval()  # Set the model to evaluation mode (important for inference)
        print(f"Model loaded successfully from {MODEL_PATH}")
    
    # --- Text Generation Example ---
    if checkpoint is not None: # Only attempt generation if model was loaded
        print("\n--- Generating Text ---")
        generated_output = generate_text(model, char_to_idx, idx_to_char, SEED_TEXT, sequence_length, num_chars_to_generate=GENERATE_LENGTH, temperature=TEMPERATURE)
        print(f"Seed: '{SEED_TEXT}'")
        print(f"Generated: {generated_output}")