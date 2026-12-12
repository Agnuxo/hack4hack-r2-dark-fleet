# PROCEDENCIA — Hack4Hack R2 "Dark Fleet"

Autor: Francisco Angulo de Lafuente (código generado en su fábrica de concursos por Grok Bot). Licencia: MIT (ver LICENSE).

## Código propio (clean-room)
Todo el código en `src/` está escrito desde cero para este reto; no se ha copiado ni consultado código de otros participantes.
- `src/features.py`: rasgos por barco (cinemática, huecos AIS, receptor/RSSI, distancia a puertos/fondeaderos, zonas protegidas por punto-en-polígono, sectores y validez de licencias por sector/fecha/arte, registro/propietario, escalas, co-localización entre barcos) y el **simulador de cambio de dominio** (`poisson_resample`: re-muestrea las trazas del Mar Arábigo con intervalos irregulares tipo gamma como en Bengala; `thin`: aclarado aleatorio).
- `src/evaluator.py`: evaluador local = macro-F1 sobre las 18 clases (las clases no predichas cuentan 0), prueba de estrés con priors desplazados (Dirichlet), y validador de formato de envío.
- `src/train.py`: LightGBM multiclase, CV estratificada 5-fold, entrenamiento sobre trazas simuladas y validación sobre otra semilla simulada (imita el mar nuevo), pesos de clase, limpieza de etiquetas opcional, ajuste de pesos por clase para macro-F1, EM de priors (Saerens et al. 2002, método publicado).
- `src/adv.py`: validación adversarial train-vs-test para detectar rasgos con desplazamiento (lista `src/fragile.txt`).
- `src/make_p2.py`: rasgos de 2ª etapa (probabilidades predichas del barco vecino).
- `src/make_sub.py`: genera y valida los CSV de envío.

## Referencias usadas solo como estudio
- `data/starter_notebook.ipynb` (organizadores): estudiado como baseline de referencia; no se reutiliza su código.

## Terceros (librerías open-source, permitidas por las reglas)
numpy, pandas, pyarrow (BSD/Apache-2.0), scikit-learn (BSD-3), LightGBM (MIT), scipy (BSD), matplotlib (Path point-in-polygon; PSF-compatible).

## Datos
Solo los datos del reto (`dataset_r2.zip`, SHA-256 bd578e78...696f534). Sin datos AIS externos, sin etiquetado manual del test. Las trazas no etiquetadas de Bengala se usan solo para rasgos de co-localización (sin etiquetas).

## Añadidos 10-12 (todo código propio, MIT)
- `src/bbse.py`: estimación de priors por matriz de confusión (BBSE, Lipton et al. 2018 — método publicado, implementación propia) y su evaluación bajo cambio de priors simulado. Resultado: no mejora a los pesos por clase → no se usa en envíos.
- `src/cap_sub.py`: pesos por clase con límites de proporción en test (research_survey, going_dark).
- `src/spoof_feats.py`, `src/geo_feats.py`: rasgos de consistencia posición/velocidad y forma de trayectoria en rejilla de 30 min (sin señal nueva suficiente; no usados en los candidatos).
- `src/seq_prep.py`, `src/seq_train.py`: CNN 1D propia (PyTorch, BSD-3) sobre secuencias de pings; no mejora la mezcla.
- **Normalización de flota de Bengala (BBNORM)** en `src/features.py`: observado en los datos no etiquetados/test de Bengala (cuantiles por tipo de buque) que velocidades ×0.83, eslora/dimensiones ×0.80 y arqueo ×0.57 respecto al Arábigo; se deshace esa escala en los rasgos de Bengala (`feats/test_bbn`, `feats/unl_bbn`). Validación local: aplicar la escala inversa a la validación simulada (`train_sim3_fleet`) baja la macro-F1 0.3535→0.3338, lo que BBNORM corrige.
- Pseudo-etiquetas (autoentrenamiento) con las 25 000 trazas NO etiquetadas de Bengala (`--pseudo`), sin usar el test.

- 10-12 07:20: P4_bbn_pseudo2 (2ª ronda de pseudo-etiquetas desde P3+N1+F4_bbn, umbral 0.55, peso 0.6) y el ensemble C_bbn_F4F6P4_w10. Código propio (src/train.py, src/make_sub.py, src/xfit_weights.py), MIT. Sin código de terceros.

- 10-12 (tarde): **BBNORM v3** en `src/features.py` (`bbnorm3`, `fleet3`, `fleet3rt`, `fleet3rt1`; funciones `sog_smooth`, `rescale_sog`). Derivada solo de los datos de la competición (diagnóstico por tipo de buque: `src/fleet_diag.py`, `src/fleet_real.py`): la velocidad suave se escala ×0.83, el ruido de reporte y el suelo <0.5 kn no; los pesqueros mantienen velocidades de tránsito ≥6 kn; las dispersiones espaciales se escalan ×0.83. Código propio, MIT, sin código de terceros.
- `src/fleetqm.py`: emparejamiento de cuantiles por tipo (probado, descartado: neutro o peor en los proxies). `src/train.py`: `--val_extra` (proxies de cambio de flota), `--train_tf`, `--fit_only`.
- Modelos: F4_bb3/F6_bb3, N1_bb3, X3_rev_fleet3 (entrenado con Arábigo a escala Bengala, dirección inversa), P5_bb3_pseudo y P6_bb3_pseudoX (auto-entrenamiento sobre trazas Bengala normalizadas, umbral 0.6/0.55). Inspiración conceptual: adaptación de dominio estándar (normalización de rasgos, auto-entrenamiento); ningún código ni modelo ajeno.

- 11-12: arreglo de reproducibilidad: run_all.sh llamaba a cap_sub.py con la sintaxis antigua (CLASS CAP) tras generalizar cap_sub.py a CLASS=CAP; run_all.sh corregido y cap_sub.py acepta ambas formas.
