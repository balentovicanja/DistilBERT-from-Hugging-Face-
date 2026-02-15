import pandas as pd

print("Učitavam books_transformed.csv...")
df = pd.read_csv('books_transformed.csv')

print(f"Učitano {len(df)} redova")

titles = df['title'].dropna().tolist()

print(f"Broj naslova: {len(titles)}")


output_file = 'book_titles.txt'
with open(output_file, 'w', encoding='utf-8') as f:
    for title in titles:
        f.write(f"{title}\n")

print(f"\nNaslovi spremljeni u: {output_file}")
print(f"Ukupan broj spremljenih naslova: {len(titles)}")
