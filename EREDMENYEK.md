# Első baseline: valóban lefuttatott mérés

TF-IDF + MultinomialNB, a tárgy és a törzs alapján. Pozitív osztály: 1 = adathalász.

- Forrásfájl: `Nazario_5.csv`.
- Forrás: https://zenodo.org/records/8339691
- Bemeneti levelek: 3065.
- Eltávolított üres / ellentmondásos / ismétlődő sorok: 0 / 0 / 40.
- Megmaradt levelek: 3025.
- Tanítás: 2420; teszt: 605.
- Rétegzett 80/20 felosztás, véletlenmag: 42.

| Mutató | Mért érték |
|---|---:|
| accuracy | 0.993388 (99.34%) |
| precision | 0.987097 (98.71%) |
| recall | 1.000000 (100.00%) |
| f1 | 0.993506 (99.35%) |

## Konfúziós mátrix

| Valós címke / jóslat | Normál (0) | Adathalász (1) |
|---|---:|---:|
| Normál (0) | 295 (TN) | 4 (FP) |
| Adathalász (1) | 0 (FN) | 306 (TP) |

Téves riasztás: 4. Fel nem ismert adathalász levél: 0.

![Konfúziós mátrix](confusion_matrix.png)

## Mit jelentenek a mutatók?

- Accuracy: az összes levél mekkora részét soroltuk helyesen be.
- Precision: a riasztások mekkora része volt valóban adathalász.
- Recall: a valódi adathalász levelek mekkora részét ismertük fel.
- F1: a precision és recall harmonikus átlaga.

## Kockázati kategóriák

A külön szabályrendszer megfigyelt kategóriaszámai a teszthalmazon:

- alacsony: 295.
- közepes: 310.
- magas: 0.

Ezek leíró darabszámok. Az adathalmaz nem tartalmaz alacsony/közepes/magas kockázati alapigazságot, ezért a kategóriák pontosságát nem mértük.

## A következtetések határai

A mérés erre a történeti, jellemzően angol nyelvű kutatási adathalmazra és erre a felosztásra érvényes. Nem igazolja a magyar vagy az éles vállalati alkalmazás minőségét. A források és levélsablonok sajátosságai javíthatják a belső teszteredményt. Az ismétlődő normalizált szövegeket eltávolítottuk, de a közel azonos sablonok, levélszálak és időbeli eltérések elkülönítése további feladat.

A melléklet- és Reply-To-adatok ebből a CSV-ből hiányoznak; ezek ellenőrzése ismeretlen. A kockázati pontszám heurisztika. A Naive Bayes modellpontszáma nincs kalibrálva, így nem tekinthető megbízható támadási valószínűségnek.

A teljes mérési adat, szoftververziók és fájlellenőrzőösszegek: `metrics.json`.
