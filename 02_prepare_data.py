import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from tqdm import tqdm

# Učitaj prvih 50,000 redova
print("Učitavam podatke...")
df = pd.read_csv('books_transformed.csv', nrows=50000)

print(f"Početni broj redova: {len(df)}")

# Uzmemo relevantne stupce
df = df[['title', 'author', 'publishDate', 'genres']].copy()

print(f"Stupovi nakon selekcije: {df.shape}")


# Očisti podatke

# 1. Ukloni redove sa NaN vrednostima
df = df.dropna(subset=['title', 'publishDate', 'genres'])
print(f"Nakon uklanjanja NaN: {len(df)} redova")

# 2. Urediti publishDate - izvuci samo godinu
def extract_year(date_str):
    """Izvuci godinu iz date stringa"""
    if pd.isna(date_str) or date_str == '':
        return None
    try:
        # Pokušaj da parsiram različite formate
        date_str = str(date_str).strip()
        # Format je obično "MM/DD/YYYY"
        if '/' in date_str:
            year = date_str.split('/')[-1]
        else:
            # Ako je samo godina
            year = date_str[-4:]
        
        year_int = int(year)
        # Provjera godine
        if 1000 <= year_int <= 2030:
            return year_int
        return None
    except:
        return None

df['publish_year'] = df['publishDate'].apply(extract_year)
df = df.dropna(subset=['publish_year'])
print(f"Nakon parsiranja godine: {len(df)} redova")

# 3. Žanr je već samo jedan (prvi) iz books_transformed.csv
# Samo očisti whitespace
df['primary_genre'] = df['genres'].str.strip()
df = df[df['primary_genre'].notna()]
print(f"Nakon provjere žanra: {len(df)} redova")

# 4. Uredi title - ukloni extra whitespace
df['title'] = df['title'].str.strip()
df = df[df['title'].str.len() > 0]
print(f"Nakon čišćenja naziva: {len(df)} redova")

# 5. Ukloni duplikate po title
df = df.drop_duplicates(subset=['title'], keep='first')
print(f"Nakon uklanjanja duplikata: {len(df)} redova")

# 6. Ukloni outliere - godine
df = df[df['publish_year'].notna()]  # Ukloni NaN godine
if len(df) > 0:
    min_year = df['publish_year'].quantile(0.01)
    max_year = df['publish_year'].quantile(0.99)
    df = df[(df['publish_year'] >= min_year) & (df['publish_year'] <= max_year)]
    print(f"Nakon filtriranja godina: {len(df)} redova")
else:
    print("GREŠKA: Nema više redova nakon filtriranja!")

# Finalni pregled
print("\n" + "="*50)
print("FINALNI PREGLED PODATAKA")
print("="*50)
print(f"Ukupan broj redova: {len(df)}")
print(f"Broj jedinstvenih žanrova: {df['primary_genre'].nunique()}")
if len(df) > 0:
    print(f"Raspon godina: {int(df['publish_year'].min())} - {int(df['publish_year'].max())}")
    print(f"\nTop 10 žanrova:")
    print(df['primary_genre'].value_counts().head(10))
else:
    print("UPOZORENJE: Malo redaka ostalo nakon filtriranja!")

# Kreiraj direktorijum za output
os.makedirs('data', exist_ok=True)

# Spremi očišćene podatke
df_output = df[['title', 'author', 'publish_year', 'primary_genre']].copy()
df_output.columns = ['title', 'author', 'year', 'genre']

df_output.to_csv('data/clean_data.csv', index=False)
print(f"\nOčišćeni podaci spremljeni u: data/clean_data.csv")

# Spremi u mape - spremi sve žanrove iz očištenih podataka
genre_list = sorted(df['primary_genre'].unique().tolist())
with open('data/genre_classes.json', 'w') as f:
    json.dump(genre_list, f, indent=2)

print(f"Svi žanrovi su spremljeni u: data/genre_classes.json")
print(f"Ukupan broj žanrova u datasetu: {len(genre_list)}")
print(f"\nBROJ PODATAKA: {len(df)}")
