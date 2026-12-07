[![Open in molab](https://molab.marimo.io/molab-shield.svg)](https://molab.marimo.io/github/fberti/mi-alapok-beadando/blob/master/haromszog_ga.py)
# Mesterséges Intelligencia Alapjai - beadandó feladat

## Kép közelítése háromszögekkel - genetikus algoritmus használatával

A program egy genetikus algoritmussal közelít egy célképet
(`celkep/coffee_64.png`) félig átlátszó háromszögekből. 

A fitnesz `1 − RMSE/255`, ahol az RMSE (*négyzetes középhiba*)  a kirajzolt kép és a célkép eltérése. Az algoritmus részei:  
versenyszelekció, egyenletes keresztezés, Gauss-mutáció és elitizmus.

### Dokumentáció

Az előírások szerinti dokumentáció a `docs/` könyvtárban található.

### Futtatás

FELHŐBEN

Előnézet, majd bejelentkezés után futtatható:

[https://molab.marimo.io/github/fberti/mi-alapok-beadando/blob/master/haromszog_ga.py](https://molab.marimo.io/github/fberti/mi-alapok-beadando/blob/master/haromszog_ga.py)

LOKÁLISAN

#### python és pip

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install "marimo>=0.23.11" numpy pillow matplotlib
marimo edit haromszog_ga.py
```

#### uv

Kell hozzá a [uv](https://docs.astral.sh/uv/getting-started/installation/).  
A függőségeket (Python ≥ 3.12, marimo, numpy, pillow, matplotlib) a fájl fejléce írja le,  
ezeket a uv első indításkor magától telepíti.

```
git clone https://github.com/fberti/mi-alapok-beadando.git
cd mi-alapok-beadando
uvx marimo edit --sandbox haromszog_ga.py
```


A notebook végén lévő kísérleteket a „Kísérletek futtatása” gomb indítja. Az első futás kb. 2 perc, utána az eredmények a `__marimo__/cache` mappából azonnal betöltődnek.

Futtatás sima scriptként (a kísérletek is lefutnak):

```
uv run haromszog_ga.py
```

