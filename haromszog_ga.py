# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.23.11",
#     "numpy",
#     "pillow",
#     "matplotlib",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import numpy as np
    import numpy.typing as npt
    from PIL import Image, ImageDraw
    import io
    import urllib.request


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Kép közelítése háromszögekkel – genetikus algoritmus

    Egy egyed $T$ félig átlátszó háromszög, egy háromszög 10 szám $[0,1]$-ben:
    $(x_1, y_1, x_2, y_2, x_3, y_3, r, g, b, a)$.
    Fitness: $f = 1 - \mathrm{RMSE}/255$ a kirajzolt kép és a célkép között.
    """)
    return


@app.function
def kirajzol(
    egyed: npt.NDArray[np.float64],
    szel: int,
    mag: int,
    hatter: tuple[int, int, int],
) -> npt.NDArray[np.uint8]:
    """Az egyed háromszögeit egymásra rajzolja egy szel * mag méretű képre."""
    kep = Image.new("RGB", (szel, mag), hatter)
    rajz = ImageDraw.Draw(kep, "RGBA")
    for h in egyed:
        rajz.polygon(
            [(h[0] * szel, h[1] * mag), (h[2] * szel, h[3] * mag), (h[4] * szel, h[5] * mag)],
            fill=(int(h[6] * 255), int(h[7] * 255), int(h[8] * 255), int(20 + h[9] * 180)),
        )
    return np.asarray(kep)


@app.cell
def _():
    # rajz teszt
    # egyed = [x1, y1, x2, y2, x3, y3, r,g,b,a]
    teszt_egyed = np.array([[0.5, 0,  1, 0.5,  0, 0.5,  1.0, 0.2, 0.2,  0.5]])
    teszt_szel = teszt_mag = 256
    teszt_hatter = (40, 60, 120)   # sötétkék
    teszt_rajz=kirajzol(teszt_egyed,teszt_szel,teszt_mag,teszt_hatter)
    mo.hstack([
        mo.md("Teszt"),
        mo.image(np.asarray(teszt_rajz))
    ], justify="start")
    return


@app.function
def fitnesz(egyed, cel, hatter):
    """Összeveti a kirajzolt egyedet a célképpel: 1 - RMSE/255."""
    mag, szel, _ = cel.shape
    hiba = np.mean((kirajzol(egyed, szel, mag, hatter).astype(np.float32) - cel) ** 2)
    return 1 - np.sqrt(hiba) / 255


@app.function
def verseny(populacio, fitneszek, rng, k=3):
    """Szelekció: k véletlen egyed közül a legjobb."""
    resztvevok = rng.integers(len(populacio), size=k)
    return populacio[resztvevok[np.argmax(fitneszek[resztvevok])]]


@app.function
def keresztezes(p1, p2, rng):
    """Egyenletes keresztezés: minden háromszög 50% eséllyel az egyik szülőtől."""
    maszk = rng.random(len(p1)) < 0.5
    return np.where(maszk[:, None], p1, p2)


@app.function
def mutacio(egyed, zaj, szigma, rng):
    """Minden szám `zaj` eséllyel Gauss-zajt kap."""
    maszk = rng.random(egyed.shape) < zaj
    return np.clip(egyed + maszk * rng.normal(0, szigma, egyed.shape), 0, 1)


@app.function
def genetikus_algoritmus(cel, hatter, haromszog, pop, generacio, mut_rata, szigma, seed=0):
    rng = np.random.default_rng(seed)
    populacio = [rng.random((haromszog, 10)) for _ in range(pop)]

    for g in range(generacio + 1):
        fitneszek = np.array([fitnesz(e, cel, hatter) for e in populacio])
        legjobb = populacio[np.argmax(fitneszek)]
        if g % 50 == 0:
            print(f"{g:4d}. generáció: legjobb {fitneszek.max():.4f}")
        if g == generacio:
            break
        # elitizmus (1 egyed) + utódok
        populacio = [legjobb] + [
            mutacio(keresztezes(verseny(populacio, fitneszek, rng),
                                verseny(populacio, fitneszek, rng), rng),
                    mut_rata, szigma, rng)
            for _ in range(pop - 1)
        ]
    return legjobb, fitneszek.max()


@app.cell
def _():
    # Githubról jön a kép, ha nincs meg helyben
    CELKEP_URL = (
        "https://raw.githubusercontent.com/fberti/mi-alapok-beadando/"
        "main/celkep/coffee_64.png"
    )
    _konyvtar = mo.notebook_dir()
    _helyi = _konyvtar / "celkep" / "coffee_64.png" if _konyvtar else None
    if _helyi is not None and _helyi.exists():
        _forras = _helyi
    else:
        with urllib.request.urlopen(CELKEP_URL, timeout=15) as _valasz:
            _forras = io.BytesIO(_valasz.read())

    cel = np.asarray(Image.open(_forras).convert("RGB"), dtype=np.float32)

    _r, _g, _b = (int(c) for c in cel.mean(axis=(0, 1)))  # a célkép átlagszíne
    hatter = (_r, _g, _b)
    legjobb, legjobb_fitnesz = genetikus_algoritmus(
        cel, hatter, haromszog=50, pop=50, generacio=300, mut_rata=0.01, szigma=0.1
    )
    return cel, hatter, legjobb, legjobb_fitnesz


@app.cell
def _(cel, hatter, legjobb, legjobb_fitnesz):
    # a háromszögeket nagyobb méretben rajzoljuk újra, a célképet pixelesen nagyítjuk
    meret = 256
    zoom= Image.fromarray(cel.astype(np.uint8)).resize((meret, meret), Image.Resampling.NEAREST)
    mo.vstack([
        mo.md(f"**Végső hasonlóság:** {legjobb_fitnesz:.4f}"),
        mo.hstack([
            mo.image(kirajzol(legjobb, meret, meret, hatter), caption="legjobb egyed"),
            mo.image(np.asarray(zoom), caption="célkép"),
        ], justify="start"),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Kísérletek

    A két legfontosabb paramétert, a populációméretet ($N$) és a mutációs rátát
    ($p_m$) változtatjuk, egyszerre mindig csak az egyiket, a többi marad az
    alapértéken ($T=50$, $N=50$, $G=300$, $p_m=0{,}01$, $\sigma=0{,}1$).
    Minden beállítás három seeddel fut.

    A ciklus ugyanaz, mint a `genetikus_algoritmus` függvényben, csak
    generációnként elmenti a legjobb fitneszt. Az eredmények lemezre
    cache-elődnek (`__marimo__/cache`), így csak az első futtatás lassú
    (kb. 2 perc), utána azonnal megvannak.
    """)
    return


@app.function
@mo.persistent_cache
def futtat_naplozva(cel, hatter, haromszog, pop, generacio, mut_rata, szigma, seed=0):
    """Ugyanaz a GA, de visszaadja a legjobb fitneszt minden generációban."""
    rng = np.random.default_rng(seed)
    populacio = [rng.random((haromszog, 10)) for _ in range(pop)]
    legjobbak = []
    for g in range(generacio + 1):
        fitneszek = np.array([fitnesz(e, cel, hatter) for e in populacio])
        legjobb = populacio[np.argmax(fitneszek)]
        legjobbak.append(float(fitneszek.max()))
        if g == generacio:
            break
        populacio = [legjobb] + [
            mutacio(keresztezes(verseny(populacio, fitneszek, rng),
                                verseny(populacio, fitneszek, rng), rng),
                    mut_rata, szigma, rng)
            for _ in range(pop - 1)
        ]
    return legjobbak


@app.cell
def _():
    KISERLET_ALAP = dict(haromszog=50, pop=50, generacio=300, mut_rata=0.01, szigma=0.1)
    KISERLET_SEEDEK = (0, 1, 2)
    SOROZATOK = {
        "pop": [10, 20, 50, 100],
        "mut_rata": [0.002, 0.01, 0.03, 0.1],
    }
    inditas = mo.ui.run_button(label="Kísérletek futtatása")
    inditas
    return KISERLET_ALAP, KISERLET_SEEDEK, SOROZATOK, inditas


@app.cell
def _(KISERLET_ALAP, KISERLET_SEEDEK, SOROZATOK, cel, hatter, inditas):
    mo.stop(
        not (inditas.value or mo.app_meta().mode == "script"),
        mo.md("A kísérletek a fenti gombbal indíthatók."),
    )
    feladatok = [
        (par, v, s)
        for par, ertekek in SOROZATOK.items()
        for v in ertekek
        for s in KISERLET_SEEDEK
    ]
    gorbek = {par: {v: [] for v in ertekek} for par, ertekek in SOROZATOK.items()}
    for par, v, s in mo.status.progress_bar(feladatok, title="Kísérletek"):
        gorbek[par][v].append(
            futtat_naplozva(cel, hatter, seed=s, **{**KISERLET_ALAP, par: v})
        )
    return (gorbek,)


@app.cell
def _(gorbek):
    osszesito = [
        {
            "paraméter": par,
            "érték": v,
            "átlag": round(float(np.mean([f[-1] for f in futasok])), 4),
            "szórás": round(float(np.std([f[-1] for f in futasok])), 4),
        }
        for par, sor in gorbek.items()
        for v, futasok in sor.items()
    ]
    mo.vstack([
        mo.md("### A legjobb fitnesz 300 generáció után (3 seed)"),
        mo.ui.table(osszesito, selection=None, pagination=False),
    ])
    return


@app.cell
def _(gorbek):
    import matplotlib.pyplot as plt

    cimek = {"pop": "populációméret (N)", "mut_rata": "mutációs ráta ($p_m$)"}
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, (parameter, sor) in zip(axs, gorbek.items()):
        for ertek, futasok in sor.items():
            ax.plot(np.mean(futasok, axis=0), label=str(ertek))
        ax.set_title(cimek[parameter])
        ax.set_xlabel("generáció")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    axs[0].set_ylabel("legjobb fitnesz (3 seed átlaga)")
    fig.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()
