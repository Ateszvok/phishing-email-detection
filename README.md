# Adathalász e-mailek felismerése – BSc szakdolgozati prototípus

Ezt a Python-projektet a szakdolgozatom gyakorlati részéhez készítettem. Arra voltam kíváncsi, hogy egy egyszerű gépi tanulási módszer mennyire tudja megkülönböztetni az adathalász e-maileket a normál levelektől, és mi történik, ha a modellt más adathalmazokon is kipróbálom.

A program a levelek tárgyát és szövegét **TF-IDF** módszerrel alakítja át, majd **Multinomial Naive Bayes** osztályozóval dönti el, hogy az üzenet legitim vagy adathalász. Ettől külön működik egy szabályalapú kockázatértékelés is: ez például a feladót, a szövegben található linkeket, a sürgető kifejezéseket és a megadott mellékletneveket vizsgálja. Az eredmény alacsony, közepes vagy magas kockázati kategória lehet.

A prototípus helyben fut, nem kapcsolódik valódi postafiókhoz, és nem küldi el a vizsgált leveleket külső AI-szolgáltatásnak.

## A projekt fájljai

| Fájl | Feladata |
|---|---|
| `download_data.py` | Az eredeti kutatási adathalmaz letöltése és ellenőrzése |
| `dataset.py` | Adatok beolvasása, tisztítása és az ismétlődő minták kezelése |
| `train.py` | A modell betanítása és az első teszt kiértékelése |
| `features.py` | A szabályalapú kockázatértékeléshez használt jellemzők |
| `risk_config.json` | Kockázati pontok és kategóriahatárok |
| `predict.py` | Egy külön megadott e-mail elemzése |
| `text_external.py` | Tesztelés a második, 2000 e-mailes adathalmazon |
| `test_bec.py` | Kiegészítő teszt szintetikus BEC-mintákon |
| `tests/test_prototype.py` | A program egyes működési ellenőrzései |
| `requirements.txt` | A szükséges Python-csomagok |

A `models` mappában található a mentett modell (`baseline.joblib`), a `reports` mappában pedig a mérési eredmények és a hozzájuk kapcsolódó fájlok.

## Telepítés és futtatás

A programot Windows alatt, **Python 3.12** környezetben használtam. A projekt mappájában PowerShellből az alábbi parancsokkal lehet létrehozni a virtuális környezetet, telepíteni a csomagokat, majd lefuttatni az első mérést:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 download_data.py
.\.venv\Scripts\python.exe -X utf8 train.py
```

Egy mintalevél elemzése:

```powershell
.\.venv\Scripts\python.exe -X utf8 predict.py --email examples/gyanus_level.json
.\.venv\Scripts\python.exe -X utf8 predict.py --email examples/normal_level.json
```

A példalevelek kitalált bemutatóadatok, nem részei a teszthalmaznak. A bemenet JSON-formátumú; a program nem olvas be közvetlenül leveleket egy e-mail-fiókból.

## A három vizsgálat eredménye

Mindhárom tesztben ugyanazt az eredetileg betanított modellt használtam. A második és a harmadik tesztnél **nem történt újratanítás**.

| Vizsgálat | Minták száma | Eredmény |
|---|---:|---|
| Első teszt – eredeti adathalmaz | 605 | 99,34% pontosság; 4 téves pozitív, 0 téves negatív |
| Második teszt – külön adathalmaz | 2000 | 83,25% pontosság; 326 téves pozitív, 9 téves negatív |
| Harmadik teszt – szintetikus BEC-minták | 254 | 79,53% visszahívás; 202 felismert és 52 fel nem ismert támadás |

Az első adathalmaz 3065 rekordjából a tisztítás után 3025 maradt. Ezekből 2420-at használtam tanításra, 605-öt tesztelésre. A második teszt egy külön, 1000 legitim és 1000 adathalász levelet tartalmazó adathalmazon készült.

A harmadik vizsgálatnál két BEC-adatfájlból indultam ki. A 299 rekordból a három semleges értékelésű mintát kizártam, majd az ismétlődések eltávolítása után **254 pozitív BEC-minta** maradt. Mivel ebben a tesztben nem voltak legitim kontrolllevelek, itt csak a visszahívást számoltam ki, nem a pontosságot, a precizitást vagy az F1-mutatót.

### A további tesztek futtatása

A második teszthez a `Phishing_validation_emails_v3.csv` fájlt a `data` mappába, a harmadikhoz a `BEC-1-human.csv` és `BEC-2-human.csv` fájlokat a `data/bec` mappába kell helyezni. Ezeket az eredeti forrásból lehet letölteni, a linkeket lent adtam meg.

Az első tanítás után a mentett modell felhasználásával futtathatók a további vizsgálatok:

```powershell
.\.venv\Scripts\python.exe -X utf8 text_external.py
.\.venv\Scripts\python.exe -X utf8 test_bec.py
```

Az eredmények többek között a `reports/metrics.json`, `reports/external_test.json` és `reports/bec_test.json` fájlokba kerülnek. A BEC-teszt az egyes minták előrejelzését a `reports/bec_predictions.csv` fájlban is elmenti.

## Felhasznált adathalmazok

- **Első teszt:** [Phishing Email Curated Datasets – Zenodo](https://zenodo.org/records/8339691), `Nazario_5.csv` (Champa, 2023).
- **Második teszt:** [Phishing validation emails dataset, Version 3 – Zenodo](https://zenodo.org/records/23954793) (Miltchev et al., 2026).
- **BEC-teszt:** [Business Email Compromise (BEC) Datasets – GitHub](https://github.com/r-dube/bec), `BEC-1-human.csv` és `BEC-2-human.csv` (Dube).

A felhasznált adathalmazok nem saját gyűjtésűek. A repozitórium elsődlegesen a saját programkód és a mérési módszer bemutatására szolgál; a külső adatfájlokért az eredeti forrásokhoz érdemes fordulni.

## Korlátok

A TF-IDF és a Naive Bayes elsősorban szöveges mintázatokból dolgozik. Nem ismeri egy vállalat belső kapcsolatait, ezért például egy vezető nevében küldött, hihető pénzügyi kérés valódiságát nem tudja ellenőrizni. A szabályalapú pontozás is csak azokat az adatokat használhatja, amelyek rendelkezésre állnak; a mellékletek tartalmát nem vizsgálja.

A tesztadatok nem helyettesítik a valós vállalati levelezésen végzett méréseket. A kapott eredményeket ezért a szakdolgozatban egy **egyszerű prototípus működésének és korlátainak** bemutatására használtam, nem egy éles vállalati védelmi rendszer teljesítményének igazolására.
