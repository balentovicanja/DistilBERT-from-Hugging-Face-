import pandas as pd
import ast

print("Učitavam books.csv...")
df = pd.read_csv('books.csv')

print(f"Početne redove: {len(df)}")
print(f"Stupci: {df.columns.tolist()}")

# Ekstrahiraj samo PRVI žanr (jer je svakom naslovu dodijeljeno više žanrova)
def get_first_genre(genres_str):
    if pd.isna(genres_str) or genres_str == '':
        return None
    
    try:
        genres_str = str(genres_str).strip()
        
        # Ako je u formatu liste: "['Romance', 'Fiction']"
        if genres_str.startswith('['):
            genres_list = ast.literal_eval(genres_str)
            if isinstance(genres_list, list) and len(genres_list) > 0:
                return genres_list[0].strip()
        
        # Ako je odvojen zarezima: "Romance, Fiction"
        elif ',' in genres_str:
            return genres_str.split(',')[0].strip()
        
        # Ako je odvojen točka-zarezima: "Romance; Fiction"
        elif ';' in genres_str:
            return genres_str.split(';')[0].strip()
        
        # Inače vrati kako je
        else:
            return genres_str.strip()
    
    except:
        return None

print("\nEkstrahiram prvi žanr...")
df['genres'] = df['genres'].apply(get_first_genre)

# Ukloni redove gdje nema žanra
df = df[df['genres'].notna()]
print(f"Nakon filtriranja (bez žanra): {len(df)}")

# Prikaži primjere
print("\nPrimjeri žanrova:")
print(df['genres'].value_counts().head(20))

# Spremi transformirani CSV
output_file = 'books_transformed.csv'
df.to_csv(output_file, index=False)
print(f"\nTransformirani podaci spremljeni u: {output_file}")
print(f"Ukupan broj redaka: {len(df)}")
print(f"Broj jedinstvenih žanrova: {df['genres'].nunique()}")
