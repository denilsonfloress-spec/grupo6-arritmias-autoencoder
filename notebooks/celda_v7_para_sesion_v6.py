# =====================================================================================
# 12. ANÁLISIS v7 — No inferioridad (nuevas hipótesis) + red de seguridad por distancia
# Pegar como celda NUEVA al final del cuaderno v6 (después de la celda del RESUMEN).
# Usa las variables ya calculadas: prop, CNN, CNNRR, CNNRRB, SEL, pool, m2, y2, recs2...
# Si el entorno de Colab se reinició, hay que "Ejecutar todo" con esta celda al final.
# =====================================================================================
from scipy.stats import wilcoxon

MARGEN_NI = 5.0                       # margen de no inferioridad (puntos porcentuales), ya definido en la v6
B_BOOT = 5000
regs = sorted(prop["por_reg"])
METRICAS = [("exactitud", "Exactitud"), ("sens_macro", "Sensibilidad macro"), ("prec_macro", "Precisión macro")]


# ---------- 12.1 Prueba de no inferioridad por registro (n = 22) ----------
def no_inferioridad(A, ref, nombre_ref, seed=0):
    rg = np.random.RandomState(seed)
    filas = []
    for met, etiqueta in METRICAS:
        a = np.array([A["por_reg"][r][met] for r in regs])
        b = np.array([ref["por_reg"][r][met] for r in regs])
        d = a - b                                                     # > 0 favorece a la propuesta
        boot = np.array([d[rg.randint(0, len(d), len(d))].mean() for _ in range(B_BOOT)])
        lo, hi = np.percentile(boot, [2.5, 97.5])                    # IC 95 % bilateral de la diferencia media
        try:
            p_ni = float(wilcoxon(d + MARGEN_NI, alternative="greater").pvalue)   # H0: diferencia <= -margen
        except ValueError:
            p_ni = np.nan
        try:
            p_sup = float(wilcoxon(d, alternative="greater").pvalue)              # superioridad (secundario)
        except ValueError:
            p_sup = np.nan
        filas.append({"comparacion": f"propuesta vs {nombre_ref}", "metrica": etiqueta,
                      "media_propuesta": a.mean(), "media_ref": b.mean(), "dif_media": d.mean(),
                      "IC95_inf": lo, "IC95_sup": hi, "p_no_inferioridad": p_ni, "p_superioridad": p_sup,
                      "registros_mejor": int((d > 0).sum()),
                      "no_inferior": bool(lo > -MARGEN_NI),          # regla principal: límite inferior > -margen
                      "superior": bool(lo > 0)})
    return filas

NI = pd.DataFrame(no_inferioridad(prop, CNN, "CNN (pre-test)")
                  + no_inferioridad(prop, CNNRR, "CNN + R-R")
                  + no_inferioridad(prop, CNNRRB, "CNN + R-R balanceada"))
NI.to_csv(f"{OUT_DIR}/registro_no_inferioridad.csv", index=False)
print(f"Margen de no inferioridad: {MARGEN_NI} puntos | bootstrap de {B_BOOT} réplicas sobre {len(regs)} registros")
display(NI.round(3))


# ---------- 12.2 Costo frente a cada control (H4) ----------
COSTO = {"param_propuesta": int(PARAM_PROP), "param_cnn": int(cnn.count_params()), "param_cnn_rr": int(cnnrr.count_params()),
         "reduccion_param_vs_cnn_%": 100 * (1 - PARAM_PROP / cnn.count_params()),
         "reduccion_param_vs_cnn_rr_%": 100 * (1 - PARAM_PROP / cnnrr.count_params()),
         "reduccion_MACs_vs_cnn_%": 100 * (1 - MACS["propuesta"] / MACS["cnn"]),
         "reduccion_MACs_vs_cnn_rr_%": 100 * (1 - MACS["propuesta"] / MACS["cnn_rr"]),
         "kB_int8_codificador": tam_kb["codificador_int8"], "kB_int8_cnn": tam_kb["cnn_int8"]}
print({k: round(v, 2) for k, v in COSTO.items()})


# ---------- 12.3 Red de seguridad geométrica: ¿cuántos latidos F/S fallados quedan lejos de su centroide? ----------
filas = []
for run in prop["runs"]:
    km, F, pred = run["km"], run["F"], run["pred"]
    d1 = km.transform(F[pool]).min(1)                 # distancia al centroide asignado (DS1, sin etiquetas)
    d2 = km.transform(F[m2]).min(1)                   # idem en DS2
    for pct in [90, 95, 99]:
        tau = np.percentile(d1, pct); fl = d2 > tau
        fila = {"ae": run["ae"], "semilla": run["s"], "percentil": pct,
                "revision_%": 100 * fl.mean(),
                "exactitud_aceptados_%": 100 * accuracy_score(y2[~fl], pred[~fl]) if (~fl).any() else np.nan,
                "arritmias_en_revision_%": 100 * (y2[fl] > 0).mean() if fl.any() else np.nan}
        for i, c in enumerate(CLASES):
            mc = y2 == i
            fila[f"{c}_marcados_%"] = 100 * fl[mc].mean()                                 # fracción de la clase enviada a revisión
            fallados = mc & (pred != i)
            fila[f"{c}_fallados_marcados_%"] = 100 * fl[fallados].mean() if fallados.any() else np.nan
            fila[f"{c}_cubiertos_%"] = 100 * ((pred == i) | fl)[mc].mean()               # detectado o enviado a revisión
        filas.append(fila)
SEG = pd.DataFrame(filas)
SEG.to_csv(f"{OUT_DIR}/registro_red_seguridad.csv", index=False)
cols = ["revision_%", "exactitud_aceptados_%", "arritmias_en_revision_%",
        "F_fallados_marcados_%", "F_cubiertos_%", "S_fallados_marcados_%", "S_cubiertos_%", "N_marcados_%"]
SEG_RES = SEG.groupby("percentil")[cols].agg(["mean", "std"]).round(2)
print("Red de seguridad (media ± desviación en las", len(prop["runs"]), "corridas):")
display(SEG_RES)

# Figura: distancia al centroide asignado por clase en DS2 (corrida representativa)
km0, F0 = prop["rep"]["km"], prop["rep"]["F"]
d1_0 = km0.transform(F0[pool]).min(1); d2_0 = km0.transform(F0[m2]).min(1)
plt.figure(figsize=(5.5, 3.2))
for i, c in enumerate(CLASES):
    plt.hist(d2_0[y2 == i], bins=60, density=True, histtype="step", lw=1.3, label=c)
for pct, ls in [(95, "--"), (99, ":")]:
    plt.axvline(np.percentile(d1_0, pct), color="k", ls=ls, lw=1, label=f"percentil {pct} (DS1)")
plt.xlabel("Distancia al centroide asignado"); plt.ylabel("Densidad"); plt.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig11_distancia_por_clase.png", dpi=200); plt.show()


# ---------- 12.4 Exportar métricas por registro de todos los modelos ----------
por_reg = []
for nombre, M in [("propuesta", prop), ("cnn", CNN), ("cnn_rr", CNNRR), ("cnn_rr_bal", CNNRRB),
                  ("pca_rr", SEL["pca"]), ("solo_morfologia", SEL["morfologia"])]:
    for r in regs:
        por_reg.append({"modelo": nombre, "registro": int(r), **M["por_reg"][r]})
pd.DataFrame(por_reg).to_csv(f"{OUT_DIR}/metricas_por_registro.csv", index=False)


# ---------- 12.5 Resumen v7 ----------
RES7 = {"margen_ni": MARGEN_NI, "no_inferioridad": NI.round(4).to_dict("records"), "costo": COSTO,
        "red_seguridad": {str(p): {c: [float(SEG_RES.loc[p, (c, "mean")]), float(SEG_RES.loc[p, (c, "std")])] for c in cols}
                          for p in SEG_RES.index}}
with open(f"{OUT_DIR}/resumen_v7.json", "w") as f:
    json.dump(RES7, f, ensure_ascii=False, default=str)
print("=" * 30, "RESUMEN v7", "=" * 30); print(json.dumps(RES7, ensure_ascii=False, default=str)); print("=" * 72)

!zip -rq salidas_v7.zip salidas_v6
try:
    from google.colab import files
    files.download("salidas_v7.zip")
except Exception as e:
    print("Descarga manual desde el panel de archivos:", e)
