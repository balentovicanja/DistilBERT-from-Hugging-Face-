import torch
import torch.nn as nn
from transformers import DistilBertTokenizer, DistilBertModel
import json
import numpy as np
import warnings

# Supresiraj HuggingFace upozorenja
warnings.filterwarnings('ignore')
import logging
logging.disable(logging.WARNING)

# GPU check
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Koristi device: {device}\n")

# Učitaj konfiguraciju
print("Učitavam konfiguraciju...")
with open('models/config.json', 'r') as f:
    config = json.load(f)

num_genres = config['num_genres']
genre_classes = config['genre_classes']
min_year = config['min_year']
max_year = config['max_year']

print(f"Broj žanrova: {num_genres}")
print(f"Žanrovi: {genre_classes}")
print(f"Raspon godina: {min_year} - {max_year}\n")

# Definiraj model (isti kao u treniranju)
class BookGenreYearModel(nn.Module):
    def __init__(self, num_genres):
        super(BookGenreYearModel, self).__init__()
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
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
            nn.Sigmoid()
        )
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        genre_logits = self.genre_head(cls_output)
        year_pred = self.year_head(cls_output)
        
        return genre_logits, year_pred

# Učitaj model
print("Učitavam model...")
model = BookGenreYearModel(num_genres=num_genres).to(device)
model.load_state_dict(torch.load('models/bert_book_model.pth', map_location=device))
model.eval()
print("Model učitan!\n")

# Inicijaliziraj tokenizer
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

def predict_book(title):
    
    # Tokeniziraj naziv
    encodings = tokenizer(
        [title],
        padding='max_length',
        max_length=128,
        truncation=True,
        return_tensors='pt'
    )
    
    input_ids = encodings['input_ids'].to(device)
    attention_mask = encodings['attention_mask'].to(device)
    
    # Predikcija
    with torch.no_grad():
        genre_logits, year_pred = model(input_ids, attention_mask)
    
    # Ekstrahiraj rezultate
    genre_idx = torch.argmax(genre_logits, dim=1).item()
    predicted_genre = genre_classes[genre_idx]
    
    # Denormaliziraj godinu
    year_normalized = year_pred.item()
    predicted_year = int(year_normalized * (max_year - min_year) + min_year)
    
    # Probability za žanr
    genre_prob = torch.softmax(genre_logits, dim=1)[0, genre_idx].item()
    
    return predicted_genre, predicted_year, genre_prob

# Interaktivna predikcija
print("="*60)
print("PREDIKTOR ŽANRA I GODINE KNJIGE")
print("="*60)
print("Unesi 'exit' za izlaz\n")

while True:
    book_title = input("Unesi naziv knjige: ").strip()
    
    if book_title.lower() == 'exit':
        print("Izlazim...")
        break
    
    if not book_title:
        print("Molim te unesi naziv knjige!\n")
        continue
    
    genre, year, confidence = predict_book(book_title)
    
    print(f"\n{'='*60}")
    print(f"Naziv knjige: {book_title}")
    print(f"Predviđeni žanr: {genre} (accuracy: {confidence*100:.1f}%)")
    print(f"Predviđena godina: {year}")
    print(f"{'='*60}\n")
