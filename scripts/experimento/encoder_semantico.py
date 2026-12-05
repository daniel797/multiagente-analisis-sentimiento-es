"""Codificador semántico contextual como variables de la regresión logística, frente a M2, con la misma validación cruzada (dev se mide una vez)."""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

AQUI = Path(__file__).resolve().parent
for sub in ("experimento", "features", "eda"):
    sys.path.append(str(AQUI.parent / sub))
import feature_utils as F
import mejora_modelo as MM
import optimizar_hiperparametros as H
import validacion_cruzada as VC

SEMILLA = 0
CLASES = ["NEG", "NEU", "POS"]
M2 = {"pal": False, "solo_lexico": True}


def codificar(textos: list[str], modelo: str, lote: int = 32, prefijo: str = "") -> np.ndarray:
    """Un vector por tuit. 'spacy:<modelo>' usa vectores estáticos (solo para probar el flujo); 'spacytrf:es_dep_news_trf' usa el transformer contextual (BETO) que viene dentro del modelo de spaCy, sin pasar por Hugging Face."""
    if modelo.startswith("spacy:"):
        import spacy
        nlp = spacy.load(modelo.split(":", 1)[1], disable=["ner", "parser"])
        return np.vstack([d.vector for d in nlp.pipe(textos, batch_size=256)]).astype(np.float32)
    if modelo.startswith("spacytrf:"):
        import spacy
        nlp = spacy.load(modelo.split(":", 1)[1], disable=["parser", "ner", "tagger", "morphologizer", "lemmatizer", "attribute_ruler"])
        return np.vstack([d._.trf_data.last_hidden_layer_state.dataXd.mean(axis=0) for d in nlp.pipe(textos, batch_size=32)]).astype(np.float32)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(modelo)
    return m.encode([prefijo + t for t in textos], batch_size=lote, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)


def con_cache(textos: list[str], modelo: str, prefijo: str, carpeta: Path) -> np.ndarray:
    huella = hashlib.sha1((modelo + prefijo + "\n".join(textos)).encode("utf-8")).hexdigest()[:10]
    f = carpeta / f"emb_{modelo.replace('/', '_').replace(':', '_')}_{huella}.npy"
    if f.exists():
        return np.load(f)
    carpeta.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    E = codificar(textos, modelo, prefijo=prefijo)
    np.save(f, E)
    print(f"embeddings {E.shape} en {time.time() - t0:.0f}s -> {f.name}", flush=True)
    return E


def matrices(train: pd.DataFrame, tr, va, E: np.ndarray, cfg: dict | None, escala: float):
    """Bloque disperso de M2 (opcional) más el embedding estandarizado con los datos de ajuste."""
    sc = StandardScaler().fit(E[tr])
    pt, pv = [], []
    if cfg is not None:
        a, b = MM.construir(train.iloc[tr], train.iloc[va], cfg)
        pt.append(a); pv.append(b)
    pt.append(csr_matrix(sc.transform(E[tr]) * escala)); pv.append(csr_matrix(sc.transform(E[va]) * escala))
    return hstack(pt).tocsr(), hstack(pv).tocsr()


def cv_emb(train: pd.DataFrame, E: np.ndarray, cfg: dict | None, escala: float, par: dict) -> dict:
    y = train["etiqueta"].to_numpy()
    oof = np.empty(len(train), dtype=object)
    proba = np.zeros((len(train), 3))
    f1s = []
    for tr, va in H.pliegues(train):
        Xtr, Xva = matrices(train, tr, va, E, cfg, escala)
        m = MM.hacer_modelo("lr", par).fit(Xtr, y[tr])
        oof[va] = m.predict(Xva)
        proba[va] = m.predict_proba(Xva)
        f1s.append(f1_score(y[va], oof[va], average="macro"))
    return {"folds": np.array(f1s), "oof": oof, "proba": proba}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="docs/validacion/tablas")
    ap.add_argument("--cache-dir", default="docs/validacion/embeddings")
    ap.add_argument("--modelo", default="paraphrase-multilingual-mpnet-base-v2", help="nombre en Hugging Face, o spacy:es_core_news_md para probar el flujo")
    ap.add_argument("--prefijo", default="", help="'query: ' para los modelos multilingual-e5")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--sin-dev", action="store_true", help="solo validación cruzada")
    a = ap.parse_args()
    T = Path(a.out_dir)
    T.mkdir(parents=True, exist_ok=True)
    etiqueta = a.modelo.replace("/", "_").replace(":", "_")

    train, dev = H.cargar(a.data_dir)
    MM.precalcular(train, dev)
    y = train["etiqueta"].to_numpy()
    todos = train["txt_base"].tolist() + dev["txt_base"].tolist()
    E_all = con_cache(todos, a.modelo, a.prefijo, Path(a.cache_dir))
    E, Ed = E_all[:len(train)], E_all[len(train):]
    print(f"train={len(train)} dev={len(dev)} dim={E.shape[1]} modelo={a.modelo}", flush=True)

    res = {"M0": MM.cv(train, {"car": False, "num": False}), "M2": MM.cv(train, M2)}
    for e in (0.05, 0.1, 0.2):
        for c in (0.3, 1.0, 3.0):
            res[f"Emb solo (esc {e}, C {c})"] = cv_emb(train, E, {"pal": False, "car": False, "solo_lexico": True}, e, {"C": c})
    for e in (0.05, 0.1, 0.2):
        res[f"M2 + emb (esc {e})"] = cv_emb(train, E, M2, e, {"C": 1.0})
    mejor_solo = max((k for k in res if k.startswith("Emb solo")), key=lambda k: res[k]["folds"].mean())
    mejor_m2e = max((k for k in res if k.startswith("M2 + emb")), key=lambda k: res[k]["folds"].mean())
    res["Voto M2 + emb"] = MM.voto(train, [res["M2"], res[mejor_solo]])
    res["Voto M2 + (M2+emb)"] = MM.voto(train, [res["M2"], res[mejor_m2e]])

    filas = []
    for k, r in res.items():
        d = VC.dif_pareada_oof(y, res["M2"]["oof"], r["oof"], n_boot=a.n_boot)
        filas.append({"modelo": k, "media": round(r["folds"].mean(), 4), "desv": round(r["folds"].std(ddof=1), 4), **{f"fold{i + 1}": round(v, 4) for i, v in enumerate(r["folds"])},
                      "dif_vs_M2": round(d["dif"], 4), "ic_vs_M2": f"{d['ic_inf']:.3f} a {d['ic_sup']:.3f}"})
    tabla = pd.DataFrame(filas).sort_values("media", ascending=False)
    tabla.to_csv(T / f"encoder_cv_{etiqueta}.csv", index=False)
    print(tabla[["modelo", "media", "desv", "dif_vs_M2", "ic_vs_M2"]].to_string(index=False), flush=True)
    if a.sin_dev:
        return

    candidatos = tabla[tabla.modelo.str.contains("emb|Emb")]
    elegido = candidatos.iloc[0]["modelo"]
    print("\nelegido en CV para dev:", elegido, flush=True)
    yd = dev["etiqueta"].to_numpy()
    escala = lambda s: float(s.split("esc ")[1].split(")")[0].split(",")[0])
    preds = {}
    Xtr, Xd = MM.construir(train, dev, M2)
    pm2 = MM.hacer_modelo("lr", {}).fit(Xtr, y)
    preds["M2"] = pm2.predict(Xd)
    prob_m2 = pm2.predict_proba(Xd)

    def ajustar(cfg_sparse, esc, par):
        sc = StandardScaler().fit(E)
        if cfg_sparse is None:
            A, B = csr_matrix(sc.transform(E) * esc), csr_matrix(sc.transform(Ed) * esc)
        else:
            a1, b1 = MM.construir(train, dev, cfg_sparse)
            A, B = hstack([a1, csr_matrix(sc.transform(E) * esc)]).tocsr(), hstack([b1, csr_matrix(sc.transform(Ed) * esc)]).tocsr()
        m = MM.hacer_modelo("lr", par).fit(A, y)
        return m.predict(B), m.predict_proba(B)

    if elegido.startswith("Emb solo"):
        c = float(elegido.split("C ")[1].rstrip(")"))
        preds["Elegido"], _ = ajustar({"pal": False, "car": False, "solo_lexico": True}, escala(elegido), {"C": c})
    elif elegido.startswith("M2 + emb"):
        preds["Elegido"], _ = ajustar(M2, escala(elegido), {"C": 1.0})
    else:
        s = mejor_solo if "(M2+emb)" not in elegido else mejor_m2e
        if "(M2+emb)" in elegido:
            _, pr = ajustar(M2, escala(s), {"C": 1.0})
        else:
            _, pr = ajustar({"pal": False, "car": False, "solo_lexico": True}, escala(s), {"C": float(s.split("C ")[1].rstrip(")"))})
        preds["Elegido"] = np.array(CLASES)[((prob_m2 + pr) / 2).argmax(1)]
    f = []
    for n, p in preds.items():
        pc = f1_score(yd, p, labels=CLASES, average=None)
        f.append({"modelo": n, "macro_f1_dev": round(f1_score(yd, p, average="macro"), 4), **{f"F1_{c}": round(v, 4) for c, v in zip(CLASES, pc)}})
    d = F.diferencias_pareadas(yd, preds, [("M2", "Elegido")], n_boot=a.n_boot, seed=SEMILLA)
    pd.DataFrame(f).assign(configuracion=elegido).to_csv(T / f"encoder_dev_resultados_{etiqueta}.csv", index=False)
    d.to_csv(T / f"encoder_dev_diferencias_{etiqueta}.csv", index=False)
    print(pd.DataFrame(f).to_string(index=False), flush=True)
    print(d.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
