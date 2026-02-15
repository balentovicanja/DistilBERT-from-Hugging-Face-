# Klasifikacija žanrova i procjena godina izdanja književnih djela

## Pregled projekta

Ovaj projekt primjenjuje duboko učenje za simultanu klasifikaciju žanra i procjenu godine izdanja knjiga na temelju njihovih naslova. Model koristi DistilBERT, distiliranu verziju BERT modela, sa arhitekturom multi-task učenja.

## Opis arhitekture

Model se sastoji od:
- **Zajedničkog enkodera**: DistilBERT koji pretvara naslov u vektorsku reprezentaciju dimenzije 768
- **Klasifikacijske glave**: Predviđa žanr knjige (10 mogućih klasa)
- **Regresijske glave**: Predviđa godinu izdanja

Korišteni žanrovi:
Classics, Fiction, History, Horror, Mystery, Novels, Philosophy, Poetry, Romance, Young Adult

## Okruženje

**Zahtjevana verzija Python-a**: Python 3.9+

### Kreiranje virtualnog okruženja

```
python -m venv .venv
```

### Aktivacija virtualnog okruženja
**
```
.\.venv\Scripts\Activate.ps1
```


## Zahtjevi

Instalacija potrebnih paketa:
```
pip install pandas numpy torch transformers scikit-learn
```

**Dodatne informacije:**
- Projekt koristi PyTorch za duboko učenje
- Transformers biblioteka od Hugging Face za DistilBERT model
- GPU podrška je dostupna ako imate CUDA instaliran (test sa `python -c "import torch; print(torch.cuda.is_available())"`)
- Za GPU treniranje preporučuje se NVIDIA GPU sa CUDA podrškom
- Dataset: https://www.kaggle.com/datasets/pooriamst/best-books-ever-dataset/data

## Struktura projekta

```
projekt/
├── 01_transform_books.py           # Transformacija books.csv u books_transformed
├── 02_prepare_data.py              # Predobrada podataka
├── 03_train_model.py               # Treniranje modela
├── 04_predict.py                   # Predikcija za naslove
├── books.csv                       # Originalni dataset 
├── books_transformed.csv           # Transformirani dataset
├── README.md                       # Dokumentacija
├── .venv/                          # Virtual environment
├── data/
│   ├── clean_data.csv              # Očišćeni podaci
│   └── genre_classes.json          # Dostupni žanrovi
├── models/
│   ├── bert_book_model.pth         # Spremljeni model
│   └── config.json                 # Konfiguracija modela
└── book_titles/
    ├── extract_titles.py           # Script za ekstraktovanje naslova
    └── book_titles.txt             # Lista svih naslova
```

## Pokretanje

### Korak 1: Transformacija podataka
```
python 01_transform_books.py
```
Transformira izvorni books.csv u books_transformed.csv gdje svaka knjiga ima samo jedan žanr.

### Korak 2: Predobrada podataka
```
python 02_prepare_data.py
```
Učitava 50,000 knjiga, čisti podatke, uklanja duplikate i sprema u clean_data.csv.

### Korak 3: Treniranje modela
```
python 03_train_model.py
```
Trenira model sa 15 epoha na 10 odabranih žanrova. Model se sprema u models/bert_book_model.pth.

### Korak 4: Predikcija na novim podacima
```
python 04_predict.py
```
Interaktivni program koji omogućava unos naslova knjige i vraća predviđeni žanr i godinu.

## Limitacije

1. Model se trenira samo na naslovu knjige, što je često nedovoljna informacija
2. Training skup sadrži samo 10 žanrova, broj nije provjeren za sve žanrove u datasetu
3. Neubalansirana distribucija žanrova u datasetu
4. Kratko tekstualno polje (naslov) može sadržavati ograničenu informaciju


