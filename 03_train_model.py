import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from transformers import DistilBertTokenizer, DistilBertModel
from torch.optim import AdamW
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, mean_absolute_error
import json
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# GPU check
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Koristing device: {device}")

os.makedirs('models', exist_ok=True)

# Učitaj podatke
print("Učitavam očišćene podatke...")
df = pd.read_csv('data/clean_data.csv')
print(f"Učitano {len(df)} redova")

# Učitaj sve dostupne žanrove
with open('data/genre_classes.json', 'r') as f:
    all_genres = json.load(f)

# Definiraj žanrove za treniranje
#genre_list = ['Biography', 'Classics', 'Fiction', 'History', 'Horror', 'Manga', 'Mystery', 'Novels', 'Paranormal', 'Philosophy', 'Poetry', 'Romance', 'Thriller', 'Comics', 'Young Adult']
genre_list = ['Classics', 'Fiction', 'History', 'Horror', 'Mystery', 'Novels', 'Philosophy', 'Poetry', 'Romance', 'Young Adult']
print(f"Žanrovi za treniranje: {genre_list}")
print(f"Broj žanrova: {len(genre_list)}")

# Filtriraj podatke - koristi samo definirane žanrove
df = df[df['genre'].isin(genre_list)]
print(f"Nakon filtriranja po definiranim žanrovima: {len(df)} redova")

# Kodiranje genre i year
label_encoder_genre = LabelEncoder()
df['genre_encoded'] = label_encoder_genre.fit_transform(df['genre'])

# Normaliziraj godine (1970-2019 -> 0-49 ili sličan range)
min_year = df['year'].min()
max_year = df['year'].max()
df['year_normalized'] = (df['year'] - min_year) / (max_year - min_year)

print(f"Broj žanrova: {len(genre_list)}")
print(f"Raspon godina: {min_year} - {max_year}")

# Izračunaj class weights za nebalansirane klase
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.unique(df['genre_encoded']), y=df['genre_encoded'].values)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
print(f"Class weights izračunati za balansiranje klasa")

# Tokeniziraj 
print("\nTokeniziram tekstove...")
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

def tokenize_text(texts, max_length=128):
    """Tokeniziraj tekstove"""
    encodings = tokenizer(
        texts,
        padding='max_length',
        max_length=max_length,
        truncation=True,
        return_tensors='pt'
    )
    return encodings['input_ids'], encodings['attention_mask']

input_ids, attention_masks = tokenize_text(df['title'].tolist(), max_length=128)
print(f"Tokenizirano: {input_ids.shape}")

# Pripremi dataset
print("\nPripremam dataset...")
targets_genre = torch.tensor(df['genre_encoded'].values, dtype=torch.long)
targets_year = torch.tensor(df['year_normalized'].values, dtype=torch.float32).unsqueeze(1)

dataset = TensorDataset(input_ids, attention_masks, targets_genre, targets_year)

# Train/Test split (80/20)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

print(f"Training set: {len(train_dataset)}")
print(f"Test set: {len(test_dataset)}")

# DataLoaders
batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Definiraj Multi-Task BERT Model
class BookGenreYearModel(nn.Module):
    def __init__(self, num_genres):
        super(BookGenreYearModel, self).__init__()
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
        # Fine-tune BERT parametara
        for param in self.bert.parameters():
            param.requires_grad = True
        
        # Genre classifier head
        self.genre_head = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_genres)
        )
        
        # Year regression head
        self.year_head = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()  # Normaliziraj [0, 1]
        )
    
    def forward(self, input_ids, attention_mask):
        # BERT enkodiranje
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # CLS token (prvi token) - koristi se za klasifikaciju
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # Proslijedi kroz oba heada
        genre_logits = self.genre_head(cls_output)
        year_pred = self.year_head(cls_output)
        
        return genre_logits, year_pred

# Inicijaliziraj model
print("\nInicijaliziram model...")
model = BookGenreYearModel(num_genres=len(genre_list)).to(device)

# Loss funkcije
loss_genre = nn.CrossEntropyLoss(weight=class_weights_tensor)
loss_year = nn.MSELoss()

# Optimizer
optimizer = AdamW(model.parameters(), lr=1e-4, eps=1e-8)

# Funkcija za treniranje
def train_epoch(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0
    
    for batch in tqdm(train_loader, desc="Training"):
        input_ids, attention_mask, genre_labels, year_labels = batch
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        genre_labels = genre_labels.to(device)
        year_labels = year_labels.to(device)
        
        optimizer.zero_grad()
        
        genre_logits, year_pred = model(input_ids, attention_mask)
        
        # Kombiniraj loss-eve
        loss_g = loss_genre(genre_logits, genre_labels)
        loss_y = loss_year(year_pred, year_labels)
        total = loss_g + loss_y  # Ukupan loss (može se dodati weight)
        
        total.backward()
        optimizer.step()
        
        total_loss += total.item()
    
    return total_loss / len(train_loader)

# Funkcija za evaluaciju
def evaluate(model, test_loader, device):
    model.eval()
    genre_preds = []
    genre_labels_list = []
    year_preds = []
    year_labels_list = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            input_ids, attention_mask, genre_labels, year_labels = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            
            genre_logits, year_pred = model(input_ids, attention_mask)
            
            genre_preds.extend(torch.argmax(genre_logits, dim=1).cpu().numpy())
            genre_labels_list.extend(genre_labels.numpy())
            
            year_preds.extend(year_pred.squeeze().cpu().numpy())
            year_labels_list.extend(year_labels.squeeze().cpu().numpy())
    
    # Evaluacijske metrike
    genre_acc = accuracy_score(genre_labels_list, genre_preds)
    genre_f1 = f1_score(genre_labels_list, genre_preds, average='weighted', zero_division=0)
    
    year_mae = mean_absolute_error(year_labels_list, year_preds)
    year_mse = mean_squared_error(year_labels_list, year_preds)
    
    return genre_acc, genre_f1, year_mae, year_mse

# Treniranje
print("\nTreniranje modela...")
num_epochs = 15
best_genre_acc = 0

for epoch in range(num_epochs):
    print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")
    train_loss = train_epoch(model, train_loader, optimizer, device)
    print(f"Training Loss: {train_loss:.4f}")
    
    genre_acc, genre_f1, year_mae, year_mse = evaluate(model, test_loader, device)
    print(f"Genre Accuracy: {genre_acc:.4f}")
    print(f"Genre F1 Score: {genre_f1:.4f}")
    print(f"Year MAE: {year_mae:.4f}")
    print(f"Year RMSE: {np.sqrt(year_mse):.4f}")
    
    # Spremi najbolji model
    if genre_acc > best_genre_acc:
        best_genre_acc = genre_acc
        torch.save(model.state_dict(), 'models/bert_book_model.pth')
        print("✓ Model spremljen")

# Spremi konfiguraciju
config = {
    'num_genres': len(genre_list),
    'genre_classes': genre_list,
    'min_year': int(min_year),
    'max_year': int(max_year),
    'device': str(device)
}

with open('models/config.json', 'w') as f:
    json.dump(config, f, indent=2)

print("\n" + "="*50)
print("TRENIRANJE ZAVRŠENO")
print("="*50)
print(f"Model spremljen u: models/bert_book_model.pth")
print(f"Konfiguracija spremljena u: models/config.json")
