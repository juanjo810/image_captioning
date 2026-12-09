# Evaluation

La evaluación puntúa predicciones (JSON + caption de cualquiera de los dos workflows) contra referencias, en dos ejes en gran medida independientes: **calidad de la caption** y **calidad semántica/estructurada**.

Todos los scripts se ejecutan como módulo desde la raíz del repo y, normalmente, en el entorno `imagecap-eval`:

```bash
python -m scripts.evaluation.<script> --help
```

## Qué script sirve para qué formato

Esta es la decisión más importante antes de evaluar nada: cuál es el esquema de tus predicciones.

| Script | `AudioSetCoreJSON` | `CoreJSON` legacy |
| --- | --- | --- |
| `evaluate_audioset_semantics.py` (5 métricas oficiales) | Sí | Sí |
| `evaluate_scene_awareness.py` | Sí | Sí |
| `evaluate_all_caption_metrics.py` | Sí (ver CHAIR abajo) | Sí |
| `evaluate_all_semantic_metrics.py` | **No** | Sí |
| `evaluate_structured_vg.py`, `evaluate_soundscape_semantics.py` | **No** | Sí |
| `build_prediction_manifest.py`, `validate_prediction_jsons.py` | Sí (rama propia) | Sí |

`evaluate_all_semantic_metrics.py` y los scripts que orquesta leen `core.entities` y `core.observed_interactions` con un default de lista vacía. Apuntados a predicciones `AudioSetCoreJSON` **no fallan**: devuelven precision/recall/F1 = 0.0, que parece un resultado válido y no lo es. Úsalos solo con predicciones generadas con `--legacy-visual-core`.

Matiz sobre `evaluate_structured_vg.py`: su mitad de **entidades** sí funciona contra `AudioSetCoreJSON` (`get_prediction_entities` ramifica y lee `core.visual_terms`), pero su mitad de **interacciones** (`get_prediction_interactions`) sigue leyendo solo `core.observed_interactions`, que el esquema audioset no tiene — como el script escribe ambas mitades en el mismo CSV, sigue clasificado como "No" en la tabla: la parte de interacciones seguiría saliendo en 0.0 de forma silenciosa.

## Las 5 métricas oficiales AudioSet

Son las métricas ontológicas que se reportan en los experimentos nuevos:

- `audioset_exact_node_f1`
- `audioset_parent_f1`
- `audioset_top_level_f1`
- `audioset_lca_similarity`
- `audioset_tree_distance_similarity`

(El scorer también escribe precision y recall de las tres primeras, más columnas diagnósticas.)

El scorer dedicado es `evaluate_audioset_semantics.py`, deliberadamente separado de `evaluate_all_semantic_metrics.py`: solo llama a `compute_audioset_metrics` + `aggregate` + `write_csv`.

```bash
python -m scripts.evaluation.evaluate_audioset_semantics \
  --manifest outputs/manifests/predictions.csv \
  --vg-object-refs data/vg_refs/vg_object_references.csv \
  --vg-relationship-refs data/vg_refs/vg_relationship_references.csv \
  --object-alias data/aliases/object_alias.csv \
  --relationship-alias data/aliases/relationship_alias.csv \
  --output outputs/metrics/audioset_summary.csv \
  --per-image-output outputs/metrics/audioset_per_image.csv
```

Ese CSV lleva todas las columnas. El recorte a las oficiales se hace en un segundo paso con `filter_metrics_csv.py` (ver abajo).

La coherencia escena/objetos **no** es una de las 5: se puntúa aparte con `evaluate_scene_awareness.py`.

### De dónde salen predicciones y referencias

`metrics/audioset_semantics.py::predicted_audioset_tag_counts` toma un `pred_source`, hoy con default `"core_nodes"`:

| Valor | Qué lee |
| --- | --- |
| `core_nodes` (default) | `core.nodes[].audioset_id` directamente del `AudioSetCoreJSON`, vía `core_nodes_tag_counts`. |
| `core_rules` (legacy) | Reglas deterministas re-derivadas en tiempo de evaluación desde `core.entities`/`core.observed_interactions`. |
| `vlm_nodes` (legacy) | El bloque legacy `acoustic_semantics.nodes` de Workflow A. |
| `union` (legacy) | Unión de `core_rules` y `vlm_nodes`. Ablation. |

`core_nodes_tag_counts` **no toca `core.scene`** en ningún caso.

`reference_audioset_tag_counts` deriva las referencias únicamente desde objetos y relaciones de Visual Genome, con las mismas reglas hoja.

`evaluate_audioset_semantics.py` no expone flag para cambiar el `pred_source`; usa el default. El flag `--audioset-pred-source` (`core_rules`, `vlm_nodes`, `union`) solo existe en el orquestador legacy `evaluate_all_semantic_metrics.py`.

## Scene awareness

`evaluate_scene_awareness.py` es el único script semántico que funciona sin cambios contra **ambos** formatos: ramifica con `is_audioset_core_json`, leyendo `core.nodes[].visual_evidence_terms` en la ruta audioset y `core.entities[].count_estimate` en la legacy. Por eso se mantiene fuera de `evaluate_all_semantic_metrics.py` y se ejecuta por separado.

```bash
python -m scripts.evaluation.evaluate_scene_awareness \
  --manifest outputs/manifests/predictions.csv \
  --vg-object-refs data/vg_refs/vg_object_references.csv \
  --object-alias data/aliases/object_alias.csv \
  --output outputs/metrics/scene_summary.csv \
  --per-image-output outputs/metrics/scene_per_image.csv
```

Columnas principales: `scene_group_known`, `pred_entity_scene_consistency`, `scene_confidence`.

`scene_confidence` reporta `"n/a"` por imagen cuando `core.scene.confidence` no existe (siempre, en Workflow A). El agregado trata `""` y `"n/a"` como ausentes, así que solo cae a `""` cuando ningún elemento del grupo tenía confianza real, en vez de promediar un cero falso.

## Métricas de caption

- `evaluate_caption_metrics.py` — CIDEr y SPICE vía `pycocoevalcap` (SPICE necesita Java).
- `evaluate_clipscore.py` — alineación imagen-caption con CLIP.
- `evaluate_chair.py` — tasa de alucinación, contra los objetos de referencia de VG y contra el propio JSON estructurado.
- `evaluate_all_caption_metrics.py` — orquesta las tres en un único CSV por configuración `(detector, scene_model, captioner)`.

```bash
python -m scripts.evaluation.evaluate_all_caption_metrics \
  --manifest outputs/manifests/predictions.csv \
  --caption-refs data/vg_refs/vg_caption_references.csv \
  --image-dir data/images \
  --vg-object-refs data/vg_refs/vg_object_references.csv \
  --object-alias data/aliases/object_alias.csv \
  --output outputs/metrics/caption_summary.csv
```

`--clip-model-name` por defecto es `openai/clip-vit-base-patch16`.

`--metrics` elige qué métricas calcular, entre `cider`, `spice`, `clipscore` y `chair` (por defecto, las cuatro). Cada métrica solo exige sus propios argumentos: `--caption-refs` para `cider`/`spice`, `--image-dir` para `clipscore` y `--vg-object-refs` + `--object-alias` para `chair`. El modelo CLIP solo se carga si se pide `clipscore`, y el CSV de salida solo contiene las columnas de las métricas calculadas. Por ejemplo, para recalcular solo CIDEr y CHAIR:

```bash
python -m scripts.evaluation.evaluate_all_caption_metrics \
  --metrics cider chair \
  --manifest outputs/manifests/predictions.csv \
  --caption-refs data/vg_refs/vg_caption_references.csv \
  --vg-object-refs data/vg_refs/vg_object_references.csv \
  --object-alias data/aliases/object_alias.csv \
  --output outputs/metrics/caption_cider_chair.csv
```

### Tokenización de CIDEr y SPICE

Referencias y captions pasan por `PTBTokenizer` (el pipeline estándar de coco-caption) antes de calcular CIDEr y SPICE. Sin ese paso, el caption conservaba mayúsculas y puntuación mientras que las referencias ya estaban normalizadas, y `"person,"` nunca coincidía con `"person"`. CIDEr es muy sensible a esto; SPICE apenas, porque analiza el texto con su propio parser.

Junto al F1 de SPICE (`SPICE`), el CSV incluye su precisión (`SPICE_P`) y su recall (`SPICE_R`), promediados por imagen. SPICE compara contra la unión de los grafos de escena de todas las referencias. Con decenas de region descriptions por imagen, esa unión tiene cientos de tuplas, así que el recall queda cerca de 0 aunque la mayoría de las tuplas del caption sean correctas. Sin la precisión, el F1 no se puede interpretar bien.

Si no se encuentra ninguna imagen en `--image-dir`, la celda de `CLIPScore` sale vacía (con `n_clipscore = 0`), no `0.0`.

### CHAIR y el formato audioset

`CHAIRi_VG` se calcula para toda fila, sea cual sea el esquema: las referencias VG son ground truth externo, independiente del formato de la predicción.

Extracción de objetos del caption:

- El vocabulario sale de los nombres de objeto anotados en VG, que tienen ruido (hay objetos anotados como `"an"`, `"there"` o `"outdoor scene"`). Se excluyen las stopwords en inglés (salvo las que también son objetos plausibles, como `fire`, `back` o `top`) y las entradas que contienen palabras de la plantilla (`image`, `scene`, `shows` y los valores de `indoor_outdoor` que inserta la plantilla: `indoor`, `outdoor`, `mixed`).
- Se elimina del caption la etiqueta de escena (`scene_label` del manifest): CHAIR mide alucinación de objetos, y la escena se evalúa aparte con `evaluate_scene_awareness.py`.
- Un objeto compuesto no puede casar a través de la puntuación (`"a computer, keyboard"` no produce `computer keyboard`), y cada tramo emparejado se consume para que una entrada más corta contenida en él no cuente dos veces.
- Singular y plural se igualan: el texto del caption, el vocabulario de VG y las referencias (objetos VG y `visual_terms`) pasan por la misma función `singularize_phrase` antes de compararse. Así `"two buses"` cuenta como `bus` y `person` casa con `people`. Son reglas de sufijo (`-sses/-xes/-ches/-shes` → sin `-es`, `-ies` → `-y`, resto → sin `-s`, protegiendo `-ss`/`-us` y palabras de 3 letras o menos) más una lista de irregulares y de singulares acabados en `s`. Se ha comprobado exhaustivamente sobre los 210 términos que puede nombrar un caption (singular, plural y plurales alternativos, contra un oráculo independiente), y sobre los pares singular/plural del archivo de alias de VG casan el 97 %; el resto son abreviaturas y erratas del propio VG. Como la misma función se aplica en ambos lados, una palabra plegada de forma imperfecta (`glasses` → `glass`) se pliega igual en todos, pero dos objetos distintos pueden coincidir (gafas y vaso). **No hay sinónimos**: `person` en el caption no casa con `man` en VG.

Los captions sin ningún objeto mencionado se excluyen del promedio de `CHAIRi_VG`/`CHAIRi_JSON` (0 de 0 no está definido), y `n_chair` cuenta los captions que sí contribuyen. Las columnas `avg_*` siguen promediando sobre todas las filas. Como el caption se genera a partir de `visual_terms`, `CHAIRi_JSON` debería salir cercano a 0: un valor alto indica un fallo del extractor.

`CHAIRi_JSON` y `avg_hallucinated_json` comparan la caption contra `core.entities` en el esquema legacy, o contra `core.visual_terms` en `AudioSetCoreJSON` — ambos son la cuenta propia del JSON de qué hay visualmente presente, solo que bajo un nombre de campo distinto. `load_json_entities` devuelve `None` (no un conjunto vacío) únicamente cuando el campo que le corresponde a ese esquema falta del todo — sin `core.entities`, o un `AudioSetCoreJSON` sin la clave `visual_terms` (predicciones generadas antes de que ese campo existiera). Esas filas se **excluyen** del promedio, en vez de contarlas como 100 % de alucinación. Si ninguna fila del grupo tenía datos, la celda del CSV sale vacía, no `0.0`.

`get_prediction_entities` (`vg_utils.py`), usado por `evaluate_structured_vg.py` y `evaluate_all_semantic_metrics.py`, ramifica igual: para `AudioSetCoreJSON` lee `core.visual_terms` canonicalizado con el mismo mapa de alias que las etiquetas de entidad legacy. Esto recupera precisión/recall/F1 de "entidades" para el formato audioset **sin tocar esos dos scripts** — pero solo para el eje de objetos: no hay equivalente de `core.observed_interactions` en `AudioSetCoreJSON`, así que las métricas de interacción siguen sin aplicar.

## Orquestador legacy

`evaluate_all_semantic_metrics.py` combina métricas VG estructuradas, soundscape/scene-awareness legacy y AudioSet. **Solo para el esquema legacy.**

| Argumento | Requerido | Descripción |
| --- | --- | --- |
| `--manifest` | sí | CSV de predicciones. |
| `--vg-object-refs` | sí | CSV con objetos VG por imagen. |
| `--vg-relationship-refs` | sí | CSV con relaciones VG por imagen. |
| `--object-alias` | sí | Mapa de alias de objetos. |
| `--relationship-alias` | sí | Mapa de alias de relaciones. |
| `--output` | sí | CSV resumen agregado. |
| `--label-space` | no | `workflow_b` u `open`; default `workflow_b`. |
| `--per-image-output` | no | CSV opcional por imagen. |
| `--audioset-pred-source` | no | `core_rules`, `vlm_nodes` o `union`; default `core_rules`. |

```bash
python -m scripts.evaluation.evaluate_all_semantic_metrics \
  --manifest outputs/manifests/predictions.csv \
  --vg-object-refs data/vg_refs/vg_object_references.csv \
  --vg-relationship-refs data/vg_refs/vg_relationship_references.csv \
  --object-alias data/aliases/object_alias.csv \
  --relationship-alias data/aliases/relationship_alias.csv \
  --label-space workflow_b \
  --audioset-pred-source core_rules \
  --output outputs/metrics/semantic_summary.csv \
  --per-image-output outputs/metrics/semantic_per_image.csv
```

Conserva métricas legacy como `entity_family_*`, `discrete_family_*`, `weighted_discrete_family_*`, `interaction_family_*`, `scene_family_known` y `background_family_known`. Son diagnóstico y comparación histórica, no evidencia principal. Ver [legacy.md](legacy.md).

## Recorte a las columnas oficiales

`filter_metrics_csv.py` recorta un CSV de métricas a las columnas oficiales de un grupo. Falla si falta alguna columna, en vez de escribir un CSV incompleto.

```bash
python -m scripts.evaluation.filter_metrics_csv \
  --input outputs/metrics/audioset_summary.csv \
  --output outputs/metrics/audioset_official.csv \
  --metric-group audioset
```

| `--metric-group` | Columnas (además de `detector`, `scene_model`, `captioner`, `n`) |
| --- | --- |
| `caption` | `CIDEr`, `SPICE` |
| `chair` | `CHAIRi_VG`, `CHAIRi_JSON`, `avg_caption_objects_mentioned`, `avg_hallucinated_vg`, `avg_hallucinated_json` |
| `scene` | `scene_group_known`, `pred_entity_scene_consistency` |
| `audioset` | las 5 oficiales |
| `legacy_soundscape` | `weighted_entity_family_f1`, `weighted_discrete_family_f1`, `acoustic_weighted_discrete_presence_recall`, `interaction_family_f1` |

El grupo `audioset` exporta las 5 métricas ontológicas (antes exportaba los alias retrocompatibles `audioset_tag_*` / `audioset_category_*`). El antiguo grupo `soundscape` se llama ahora `legacy_soundscape`, documentando que las métricas soundscape basadas en familias VG son secundarias.

El grupo `scene` se aplica al CSV de `evaluate_scene_awareness.py`, no al de AudioSet: son ficheros distintos.

## Validación previa

Antes de puntuar, conviene validar los JSON de predicción contra el esquema:

```bash
python -m scripts.evaluation.validate_prediction_jsons \
  --input outputs/pilot_vg/visual_json_audioset/grounding_dino_resnet50 \
  --output outputs/metrics/validation.csv
```

También ramifica con `is_audioset_core_json`. Para predicciones audioset comprueba:

- consistencia de `extended.grounding[].node_id` contra `core.nodes`
- `audioset_id_valid_ratio` — que cada `audioset_id` resuelva en la ontología
- `visual_evidence_terms_valid_ratio` — que los `visual_evidence_terms` de cada nodo sean subconjunto del vocabulario detectable compartido, contado aparte del ratio anterior
- `visual_evidence_terms_subset_of_visual_terms_ratio` — que los `visual_evidence_terms` de cada nodo sean además subconjunto de `core.visual_terms` (lo que el modelo/detector realmente declaró ver, no solo del vocabulario global)
- `n_visual_terms` — tamaño de `core.visual_terms`

`visual_evidence_terms_valid_ratio` y `visual_evidence_terms_subset_of_visual_terms_ratio` deberían ser siempre 1.0 en predicciones generadas después de la restricción de `node_type` en Workflow A: el validador de generación descarta el nodo entero en vez de emitirlo con evidencia vacía o no declarada. Un valor por debajo de 1.0 solo aparece con predicciones anteriores a ese cambio.

Para predicciones legacy comprueba en cambio la consistencia `entity_id` / `extended_ids`.

## Inputs requeridos

### Manifest CSV

El loader usa `csv.DictReader` y necesita como mínimo:

```text
image_id,json_path,detector,scene_model,captioner
```

`json_path` apunta al JSON de predicción; `detector`, `scene_model` y `captioner` agrupan el summary. Construye el manifest con `build_prediction_manifest.py` — ver [data_and_manifests.md](data_and_manifests.md).

### Referencias Visual Genome

```text
vg_object_references.csv        image_id,objects            # objetos separados por |
vg_relationship_references.csv  image_id,relationships      # tripletas subject::predicate::object separadas por |
vg_caption_references.csv       image_id,reference_caption  # una fila por caption de referencia
```

Se generan con `build_vg_references.py`. Ojo con un detalle de los dumps de VG: el script lee solo `names` en subject/object de las relaciones, pero VG guarda `name` (singular) en la gran mayoría. Si no normalizas `name` → `names` al preparar los datos, `vg_relationship_references.csv` sale casi vacío.

### Alias maps

Se cargan con `load_alias_map` de `scripts/evaluation/vg_utils.py`, en formato `canonical,alias1,alias2,...`. Los ficheros `object_alias.txt` y `relationship_alias.txt` que distribuye Visual Genome ya vienen en ese formato.

`vg_utils.py` es la fontanería compartida (canonicalización de etiquetas, mapas de alias, carga de predicciones, extracción de entidades/interacciones, `is_audioset_core_json`). Revísalo antes de añadir un script de métricas nuevo, para no reimplementar la normalización.

## Summary vs per-image

- `--output`: CSV agregado por `(detector, scene_model, captioner)`.
- `--per-image-output`: CSV por imagen, con información diagnóstica.

El summary omite campos diagnósticos largos como listas de tags y rutas de nodos.

## Intervalos de confianza y tests pareados

El summary da medias; no dice cuánta incertidumbre tienen ni si dos sistemas difieren más de lo que explicaría el muestreo de imágenes. `bootstrap_stats.py` trabaja sobre los CSV `--per-image-output` (AudioSet o scene) y **no vuelve a ejecutar nada**:

```bash
python -m scripts.evaluation.bootstrap_stats \
  --per-image outputs/metrics/audioset_per_image_gemma_five.csv:A-gemma-five \
  --per-image outputs/metrics/audioset_per_image_gemma_det.csv:A-gemma-det \
  --per-image outputs/metrics/audioset_per_image_owlv2.csv:B-owlv2 \
  --per-image outputs/metrics/audioset_per_image_gdino.csv:B-gdino \
  --compare A-gemma-det:B-owlv2 --compare A-gemma-five:A-gemma-det --compare B-owlv2:B-gdino \
  --n-boot 10000 --seed 0 \
  --output-dir outputs/metrics/stats/audioset
```

- `PATH:LABEL` da nombre a cada sistema; sin etiqueta, se usa `detector/scene_model/captioner` de cada fila (vale también un único CSV con varias configuraciones).
- `ci_summary.csv`: media e IC 95 % por bootstrap percentil (remuestreo de imágenes). Para los CSV AudioSet añade cuántas imágenes tienen pseudo-referencia vacía (`n_empty_ref`), cuántas tienen predicción y referencia vacías a la vez (`n_empty_both`, que `prf` puntúa 1.0) y la media sobre el subconjunto con referencia no vacía y sobre el que excluye vacío-vacío. Estas tres cifras deben acompañar a cualquier F1 que se reporte.
- `paired_comparisons.csv`: para cada `--compare A:B`, diferencia de medias pareada por imagen con IC bootstrap, p del test de permutación por cambio de signo, p de Wilcoxon signed-rank (si `scipy` está instalado), ambas con corrección de Holm, tasas de victoria/empate y correlación rango-biserial como tamaño de efecto. La familia de Holm es, por defecto, el conjunto completo de (métrica, par); `--holm-family metric` corrige por métrica.
- `--strata-csv image_id,stratum` hace el bootstrap estratificado (p. ej. por el grupo de escena con el que se construyó el subset).
- `--align common` (default) restringe todos los sistemas a las imágenes que comparten, para que las medias sean comparables; avisa de cuántas descarta por sistema.
- `--ref-filter nonempty|empty` separa dos cosas que la media global mezcla. Con `nonempty` solo entran las imágenes cuya pseudo-referencia tiene al menos un nodo: es donde se compara de verdad cuánto recupera cada sistema. Con `empty` solo entran las de pseudo-referencia vacía; ahí cada métrica vale 1.0 si el sistema no predijo nada y 0.0 si predijo algo, así que la media es la **tasa de abstención**. Un sistema que predice poco gana en la segunda y pierde en la primera, y la media global no deja verlo. Conviene reportar las dos.
- `summary.md` tiene las mismas tablas en Markdown.

Mantén la lista de `--compare` corta y decidida de antemano: cada par entra en la corrección múltiple.

## Varianza entre ejecuciones (semillas)

Workflow A muestrea de un VLM: una ejecución es una sola extracción. `seed_variance.py` cuantifica cuánto se mueve un resultado entre ejecuciones de la misma configuración (un *brazo*: mismo modelo y sampling, distinta semilla) y compara brazos entre sí. Trabaja sobre el CSV por imagen de AudioSet:

```bash
python -m scripts.evaluation.seed_variance \
  --per-image outputs/seeds_500/audioset_per_image.csv \
  --manifest outputs/seeds_500/manifest.csv \
  --seeds 1 2 3 \
  --arm "gemma_paper=unknown/gemma4_paper_seed{seed}_deterministic/template" \
  --arm "qwen_paper=unknown/qwen36_paper_seed{seed}_deterministic/template" \
  --compare qwen_paper:gemma_paper \
  --n-images 500 --output-dir outputs/seeds_500/stats_deterministic
```

- `--arm NOMBRE=ETIQUETAS`: lista separada por comas o un patrón con `{seed}` que se expande con `--seeds`. Un brazo puede tener una sola ejecución (p. ej. un detector determinista traído de otra evaluación con un segundo `--per-image`): no tiene dispersión entre semillas, pero se puede comparar.
- Todas las cifras usan las imágenes que tienen **todas** las ejecuciones de todos los brazos; el número de imágenes propio de cada ejecución (y la tasa de fallo, con `--n-images`) se reporta aparte.
- Por ejecución y por brazo, la métrica se da sobre todas las imágenes, sobre las de pseudo-referencia no vacía y sobre las de pseudo-referencia vacía (tasa de abstención), con media, desviación típica, mínimo y máximo entre ejecuciones.
- Estabilidad: Jaccard medio entre los conjuntos de nodos que dos ejecuciones predicen para la misma imagen y proporción de imágenes con conjuntos idénticos. Sirve también como prueba de consistencia de las explicaciones.
- `--compare A:B`: diferencia de la métrica promediada por imagen sobre las ejecuciones de cada brazo, con IC bootstrap pareado y test de permutación, más el rango de esa diferencia sobre todos los emparejamientos semilla-contra-semilla (si cambia de signo, la conclusión depende de qué semillas se comparen).
- Con `--manifest` añade cuántos términos nombró el modelo y cuántos sobrevivieron al mapeo, leídos del `metadata` de cada predicción.

La proyección determinista de cada ejecución se obtiene sin servidor con `python -m scripts.rerun_workflow_a_call4 --source-dir <run> --deterministic-only`, que escribe `<run>_deterministic`. Al construir el manifest, pasa a `build_prediction_manifest.py` los subdirectorios `json/` de cada ejecución, no el directorio de la ejecución: con este último también recogería `failed/*.json` y `retry_report.json` como si fueran predicciones.

## Sensibilidad de la métrica de escena a los pesos

Las dos métricas de consistencia de escena ponderan cada familia de entidades con un peso fijado a mano (`FAMILY_WEIGHTS`, en [0.35, 1.00]). `scene_weight_sensitivity.py` comprueba si el **ranking** de sistemas depende de esos valores. Con `--target gt` (por defecto) analiza `gt_entity_scene_consistency`: la proporción ponderada de objetos de referencia de Visual Genome cuya familia es esperable en el grupo de escena que predijo el sistema. Solo depende de la etiqueta de escena predicha, así que evalúa el paso de escena (Places365 en Workflow B, las llamadas de escena del VLM en Workflow A), no las entidades detectadas ni los nodos AudioSet; por eso dos sistemas que comparten predicción de escena empatan exactamente y conviene pasar con `--systems` uno por cada fuente de escena distinta. Con `--target pred` analiza `pred_entity_scene_consistency`, la misma puntuación sobre la evidencia del propio sistema, que vale 0 cuando no hay ningún nodo predicho. Los sistemas se restringen a las imágenes que comparten. Lee una vez los JSON del manifest y recalcula solo la puntuación ponderada bajo: pesos por defecto (comprobación: reproduce `family_evidence_score` exactamente), pesos uniformes, permutaciones de los pesos entre familias, leave-one-family-out y `--n-draws` vectores aleatorios en `[--weight-min, --weight-max]`.

```bash
python -m scripts.evaluation.scene_weight_sensitivity \
  --manifest outputs/manifests/predictions_all.csv \
  --vg-object-refs data/vg_refs/vg_object_references.csv \
  --object-alias data/aliases/object_alias.csv \
  --target gt \
  --systems unknown/workflow_a_gemma4/template unknown/workflow_a_qwen/template owlv2/densenet161/template owlv2/resnet50/template \
  --n-draws 1000 --seed 0 \
  --output-dir outputs/metrics/stats/scene_sensitivity
```

`summary.md` reporta la fracción de sorteos que conservan el ranking por defecto, la estabilidad de cada par adyacente, la distribución de Kendall τ-a respecto al ranking por defecto y el rango de la métrica por sistema; `conditions.csv` y `draws.csv` tienen el detalle. `conditions.csv` lleva siempre las dos métricas; el ranking, los sorteos y el resumen siguen la elegida con `--target`.

## Estudio humano de plausibilidad

Todo lo anterior mide acuerdo con pseudo-referencias derivadas con las mismas reglas que usan los sistemas. La referencia independiente es un estudio de anotación humana: `build_plausibility_pool.py` prepara el paquete para los anotadores, `sample_representativeness.py` comprueba que la muestra de imágenes es típica del conjunto de evaluación, `split_plausibility_study.py` divide el estudio en partes que conservan los estratos y `analyze_plausibility.py` calcula el acuerdo entre anotadores, el consenso y las métricas por sistema contra ese consenso. Protocolo, guía para anotadores y comandos: [plausibility_study.md](plausibility_study.md).

## Nota sobre Visual Genome

Visual Genome no contiene ground truth acústico. Las referencias AudioSet se generan como **pseudo-referencias** proyectando objetos y relaciones visuales sobre la ontología. Usa los términos "AudioSet pseudo-references" o "acoustic-semantic pseudo-references", nunca "ground truth acústico".
