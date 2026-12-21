# Estudio humano de plausibilidad

La evaluación automática compara las predicciones con pseudo-referencias derivadas de Visual Genome mediante las mismas reglas que usan los sistemas. Mide acuerdo con esas reglas, no si un sonido es plausible en la imagen. Este estudio aporta una referencia independiente: personas que juzgan, sin saber qué sistema propuso qué, si cada sonido se oiría en la escena, si cada objeto citado como evidencia se ve de verdad y si la etiqueta de escena predicha describe el lugar.

Este documento tiene dos partes: el protocolo para quien coordina el estudio y la guía para quien anota.

## Parte 1. Protocolo (coordinación)

### Qué se anota

Para cada imagen se construye un *pool* con:

- todos los nodos AudioSet predichos por cualquiera de los sistemas comparados;
- los nodos de la pseudo-referencia de esa imagen;
- dos sonidos al azar del vocabulario del estudio, que no proponía nadie para esa imagen. No son una trampa: dan la tasa de plausibilidad de un sonido cualquiera, que sirve de línea base;
- los términos visuales que algún sistema citó como evidencia, más un término al azar;
- las etiquetas de escena que predijo cada fuente de escena para esa imagen: los dos clasificadores Places365 de Workflow B y los dos VLM de Workflow A.

Cada anotador responde tres preguntas por imagen:

1. **Lugar:** ¿describe la etiqueta el tipo de lugar de la foto? (Sí / En parte / No).
2. **Objetos:** ¿se ve en la imagen? (Sí / No / Dudoso).
3. **Sonidos:** en una grabación de unos 10 segundos hecha en el lugar y el momento de la foto, ¿se oiría? (Sí / Posible / Improbable / No). Con «Improbable» o «No» se pide el motivo: no hay fuente, fuente inactiva, no encaja con el lugar, u otro.

La pregunta de lugar es la comprobación humana del paso de escena. La métrica automática de consistencia de escena depende de 13 grupos, 9 familias y unos pesos fijados a mano; el juicio humano sobre la etiqueta no depende de nada de eso y permite ver si la métrica automática lo sigue.

### Cómo se eligen las imágenes

- **Población:** las imágenes de la evaluación automática (3.000 de Visual Genome).
- **Selección:** un solo sorteo sobre toda la población, aleatorio, con semilla fija (`--seed`) y estratificado con asignación proporcional. No hay subconjuntos intermedios.
- **Estratos:** el grupo de escena de la imagen cruzado con que su pseudo-referencia esté vacía o no.
  - El grupo de escena es uno de los 13 de la métrica de escena, tal como lo asigna la etiqueta Places365 que predice `--strata-scene-system` (por defecto `owlv2/densenet161`, el clasificador DenseNet161). Garantiza que la muestra reproduce la mezcla de tipos de escena de la evaluación y permite desglosar los resultados por grupo.
  - La referencia vacía o no vacía cambia qué mide la métrica: con referencia vacía, abstención; con referencia no vacía, acierto.
- **Asignación:** a cada estrato le corresponden las imágenes proporcionales a su tamaño, redondeando por restos mayores. La muestra queda autoponderada: las medias de la muestra estiman las de la población sin pesos.
- **Piloto:** se saca igual, entre las imágenes que no entraron en el estudio.
- No se filtra por contenido, por dificultad ni por el resultado de ningún sistema. Tampoco se excluyen las imágenes en que algún sistema falló: en el análisis esa imagen no cuenta para ese sistema.

El estrato usa la predicción de un clasificador, no una verdad de escena, porque Visual Genome no la tiene. Para estratificar basta: una variable de estratificación no necesita ser correcta, solo conocerse antes del sorteo para todas las imágenes.

Con asignación proporcional los grupos poco frecuentes en Visual Genome quedan con pocas imágenes. `sampling_strata.csv` dice cuántas hay de cada estrato en la población, en el estudio y en el piloto; esa tabla va al apéndice del artículo. Las listas de identificadores están en `study_main.json` y `study_pilot.json` y conviene publicarlas: son lo que hace reproducible la muestra.

### Preparar el paquete

```bash
python -m scripts.evaluation.build_plausibility_pool \
  --manifest outputs/manifests/3000/predictions_manifest_3000.csv \
  --per-image outputs/final_metrics/stats_3000/audioset_per_image.csv \
  --scene-per-image outputs/final_metrics/stats_3000/scene_per_image.csv \
  --image-dir ../data/subsets/vg_5000_images \
  --n-images 300 --n-pilot 30 --seed 0 \
  --output-dir outputs/plausibility_v2
```

`--scene-per-image` es el CSV por imagen de `evaluate_scene_awareness.py`. De él salen el grupo de escena de los estratos y las etiquetas de escena que se juzgan. Sin esa opción el sorteo se estratifica solo por referencia vacía y no hay pregunta de lugar. `--image-ids` restringe las candidatas a una lista; por defecto son todas las de `--per-image`.

Genera en `--output-dir`:

| Fichero | Para quién | Qué es |
| --- | --- | --- |
| `images/` | anotadores | Copia de las imágenes seleccionadas. |
| `annotate_pilot.html` | anotadores | Página de anotación del piloto (30 imágenes distintas de las del estudio). |
| `annotate_main.html` | anotadores | Página de anotación del estudio (300 imágenes). |
| `study_*.json` | nadie en particular | Los ítems que lleva dentro cada página. No contienen nombres de sistema. |
| `key_*.json` | **solo coordinación** | Qué sistema predijo cada nodo y con qué evidencia; qué nodos son de referencia o aleatorios; qué fuente predijo cada etiqueta de escena; el estrato de cada imagen. Hace falta para el análisis. **No se entrega a los anotadores.** |
| `sampling_strata.csv` | coordinación | Imágenes por estrato en la población, en el estudio y en el piloto. |

Con los mismos argumentos el generador produce exactamente los mismos ficheros, así que se puede volver a ejecutar para actualizar las páginas sin que cambien los ítems ni las claves. Si la carpeta `images/` de destino tiene imágenes de otra selección, se detiene: cada diseño va en su carpeta.

### Comprobar que la muestra es representativa

Antes de repartir, se compara la muestra con la población en lo que la evaluación ya sabe de cada imagen:

```bash
python -m scripts.evaluation.sample_representativeness \
  --per-image outputs/final_metrics/stats_3000/audioset_per_image.csv \
  --scene-per-image outputs/final_metrics/stats_3000/scene_per_image.csv \
  --sample study_300=outputs/plausibility_v2/study_main.json \
  --sample pilot_30=outputs/plausibility_v2/study_pilot.json \
  --output-dir outputs/plausibility_v2/representativeness
```

Compara la proporción de referencias vacías, los nodos de referencia por imagen, las categorías AudioSet de primer nivel que toca la referencia, el F1 automático y el número de nodos de cada sistema, y el grupo de escena. Para cada característica da la media en la población, la media en la muestra y un p de Monte Carlo: la proporción de subconjuntos aleatorios del mismo tamaño cuya media se aleja de la población al menos tanto como la de la muestra. Con unas cuarenta características, dos o tres por debajo de 0,05 son lo esperable por azar; el resumen las cuenta. En las variables de los estratos la muestra coincide con la población por construcción; lo informativo es el resto. La tabla de `summary.md` sirve tal cual para el apéndice del artículo.

### Dividir el estudio en partes

Una división en partes sirve para repartir una valoración más entre anotadores que no pueden hacer el estudio entero. Las partes tienen el mismo tamaño y conservan los estratos:

```bash
python -m scripts.evaluation.split_plausibility_study \
  --page outputs/plausibility_v2/annotate_main.html \
  --key outputs/plausibility_v2/key_main.json \
  --parts 2 --seed 0
```

De la clave solo se leen los estratos de cada imagen. En lugar de `--key` se pueden pasar `--per-image` y `--scene-per-image`, y los estratos se recalculan como en el generador. Dentro de cada estrato las imágenes se barajan con la semilla y se reparten por turno, así que cada parte es a su vez una muestra estratificada de la evaluación.

Escribe, junto a la página original, una página por parte (`annotate_main_part1.html`, …), la lista de imágenes de cada una y la tabla de estratos por parte. Las páginas de las partes conservan el identificador del estudio, de modo que sus CSV se analizan con la misma clave y el mismo comando; solo cambian el nombre del fichero que exportan (`plausibility_v2_main_part1_<código>.csv`) y guardan su progreso por separado. Las listas de la división usada en el artículo están en `resources/plausibility_v2/`.

Cómo se usa en el estudio del artículo, fijado antes de anotar:

- **Dos anotadores hacen las 300 imágenes**, con `annotate_main.html` o con su versión ampliada (apartado siguiente).
- **Otros dos hacen una mitad cada uno:** uno la parte 1 y otro la parte 2. Entre los dos dan la tercera valoración de cada imagen.
- **Con tres valoraciones decide la mayoría.** Equivale a que el tercero decida donde los dos primeros no coinciden; donde coinciden, su respuesta no cambia el resultado.
- **Quien hace una parte sigue el orden de la página, sin saltar imágenes.** La página baraja las imágenes con el código del anotador, así que, si no llega al final, las que completó son un subconjunto al azar de su parte. Las imágenes sin tercera valoración se quedan con dos y sus desacuerdos se resuelven con la regla de empate.
- **El estudio son las 300 imágenes.** La división no cambia la muestra ni las métricas; solo decide quién da la tercera valoración de cada imagen.

Lo que no se hace es dar a cada anotador una parte distinta sin que nadie las haga todas. Cada imagen tendría una sola valoración: no se podría medir el acuerdo ni aplicar la regla de consenso, y el efecto del anotador se confundiría con el de las imágenes.

Una división también permite anotar por etapas: todos hacen la parte 1, que es por sí sola una muestra estratificada de la evaluación, y la parte 2 solo si da tiempo. No es el diseño del artículo. Con 150 imágenes en lugar de 300 los intervalos son 1,4 veces más anchos y los grupos de escena pequeños quedan con una a cuatro imágenes.

### Ampliar las páginas para sistemas que no están en el pool

El pool se forma con los ocho sistemas del estudio. Un sistema que se evalúa después (un baseline externo) propone sonidos que no están en el pool y que nadie juzgaría. Mientras algún anotador no haya empezado, su página se puede ampliar con esos sonidos:

```bash
python -m scripts.evaluation.extend_plausibility_pool \
  --page outputs/plausibility_v2/annotate_main.html \
  --key outputs/plausibility_v2/key_main.json \
  --manifest outputs/manifests/3000/predictions_manifest_direct.csv \
  --manifest outputs/manifests/3000/predictions_manifest_clip.csv \
  --system gemma_direct=unknown/workflow_a_gemma4 \
  --system qwen_direct=unknown/workflow_a_qwen \
  --system clip=unknown/clip_zeroshot_vith14_nonempty \
  --system clip_conservative=unknown/clip_zeroshot_vith14 \
  --part-ids resources/plausibility_v2/plausibility_v2_main_part1_ids.txt \
  --part-ids resources/plausibility_v2/plausibility_v2_main_part2_ids.txt
```

Escribe `annotate_main_plus.html` (el estudio entero), una página por cada fichero de `--part-ids` (`annotate_main_plus_part1.html`, …) y `key_main_plus.json`, que es privada como la clave original. No hace falta haber generado antes las páginas de las partes: las ampliadas salen directamente de las listas de imágenes.

Lo que añade a cada imagen son los sonidos que proponen los sistemas externos y el pool no tiene, y los términos visuales que esos sistemas citan como evidencia. Lo que garantiza:

- **La página ampliada contiene la original, ítem a ítem.** Mismas imágenes, mismos sonidos (también los aleatorios), mismos términos y mismas etiquetas de lugar. No se sortea ni se quita nada. Las respuestas de quien usa la página original y las de quien usa la ampliada se refieren a los mismos ítems y se analizan juntas.
- **Los sonidos añadidos van mezclados con los demás.** Nadie ve cuáles son.
- **El identificador del estudio no cambia.** Las páginas ampliadas llevan una etiqueta que solo afecta al nombre de los ficheros que exportan (`plausibility_v2_main_plus_<código>.csv`) y mantiene su progreso separado.

Cómo se usa en el estudio del artículo, fijado antes de anotar:

- Los sistemas externos son el MLLM directo (los dos modelos) y el baseline zero-shot de similitud imagen–texto (sus dos puntos de operación).
- A2 recibió su paquete antes de la ampliación y anota con la página original. A1, A3 y A4 anotan con las ampliadas.
- **Los sonidos añadidos no forman parte del pool del estudio.** No entran en la cobertura, en el F1 ni en el acuerdo de los ocho sistemas, que quedan exactamente como sin ampliación. Solo sirven para puntuar a los sistemas externos, en una tabla aparte.
- **Un sonido añadido cuenta como juzgado con dos valoraciones o más** (`--min-ratings-extra`, 2 por defecto): la de A1 y la de A3 o A4. Con dos valoraciones vale la regla conservadora, las dos tienen que coincidir, y se reporta también la lectura contraria. Donde A3 o A4 no lleguen, el sonido queda sin juzgar y entra en las cotas.
- **Todas las anotaciones del estudio se analizan con `key_main_plus.json`**, también las de A2. El análisis se detiene si encuentra respuestas de una página ampliada y se le ha dado la clave original.
- Los sistemas externos no entran en las comparaciones pareadas del estudio.

Lo que hay que declarar: los sonidos añadidos tienen dos valoraciones y no tres, una de ellas del autor que coordina; A1 sabe que su página incluye sonidos de los sistemas externos y cuántos son en total, pero no cuáles; y A2 juzga cada imagen con una lista algo más corta que los demás.

### Anotadores

En el estudio del artículo hay cuatro anotadores:

| Código | Qué anota | Qué sabe del diseño |
| --- | --- | --- |
| **A1** | El piloto y las 300 imágenes, con la página ampliada | Es el autor que coordina el estudio: prepara el paquete y ejecuta el análisis. Sabe que hay ítems aleatorios y cómo se forma el pool. |
| **A2** | El piloto y las 300 imágenes, con la página original | Nada. Solo recibe su paquete y la guía de la Parte 2; no se le cuenta el diseño ni se le enseña la Parte 1 de este documento. |
| **A3** | El piloto y la parte 1 (150 imágenes), con la página ampliada | Como A2. |
| **A4** | El piloto y la parte 2 (150 imágenes), con la página ampliada | Como A2. |

A1 y A2 son autores del artículo. De A3 y A4 se deja escrito aquí, antes de empezar, si lo son y qué relación tienen con el proyecto: **pendiente de completar**.

Cada imagen tiene así tres valoraciones: la de A1, la de A2 y la de A3 o A4. Es el esquema con que se etiquetó AudioSet: tres evaluadores por segmento y voto por mayoría (Gemmeke et al., 2017, sección 3.1). Allí la tercera valoración solo se pedía cuando las dos primeras no coincidían. Aquí A3 y A4 valoran todos los ítems de sus imágenes sin saber en cuáles hay desacuerdo: el consenso es el mismo y además se puede medir el acuerdo entre los tres.

Que anoten autores es la principal limitación del estudio y hay que declararla. Lo que la acota:

- **No saben qué están juzgando.** Ninguno ve qué sistema propuso cada sonido, ni cuáles son de la pseudo-referencia o aleatorios, ni qué fuente predijo cada etiqueta de escena. Un sesgo a favor del trabajo propio no puede dirigirse a sabiendas a un sistema concreto.
- **Orden distinto.** Cada anotador ve las imágenes y los ítems barajados con su código.
- **Anotación independiente.** No comentan casos durante el estudio. Se reporta el acuerdo (alfa de Krippendorff), entre todos y por pares.
- **Línea base de azar.** Los sonidos aleatorios miden cuánto tiende cada anotador a decir que sí: si los juzgan plausibles a menudo, los juicios son laxos.
- **Mayoría de tres.** Con tres valoraciones no hay empates, y dos de las tres son de anotadores que no conocen el diseño: A1 no decide solo ningún ítem. Su respuesta solo inclina el resultado cuando los otros dos no coinciden entre sí.
- **Regla conservadora donde falte la tercera valoración.** Si A3 o A4 no completan su parte, sus imágenes pendientes quedan con dos valoraciones. En ellas un sonido cuenta como plausible solo si lo dicen los dos, y lo mismo para objetos y etiquetas de escena. Se reporta también la lectura contraria, en la que basta uno.
- **Resultados sin A1.** Todas las tablas se repiten sin las respuestas de A1: el consenso es entonces el de A2 con A3 o A4, dos anotadores que no conocen el diseño. Si las conclusiones se mantienen, no dependen de lo que sabe A1.
- **Resultados solo con A1 y A2.** Son los dos que valoran todas las imágenes. Se reportan con las dos reglas de empate: ítem a ítem, cualquier forma de resolver sus desacuerdos, también la tercera valoración, da un resultado entre esas dos. Juntas muestran cuánto dependen las conclusiones de los ítems en que no coinciden.
- **Sin resultados por sistema hasta el final.** Como A1 es quien ejecuta el análisis, mientras dura la anotación solo se usa `--agreement-only`, que no calcula nada que dependa de qué sistema propuso cada ítem. El análisis completo del estudio se ejecuta por primera vez cuando todos han terminado. A1 tampoco abre `key_main.json` ni `key_main_plus.json`, ni compara su página con la original. Con `--agreement-only` la lista de desacuerdos solo lleva ítems del estudio: los añadidos no aparecen, porque la columna vacía de A2 los delataría.
- **Datos publicados.** Las respuestas de cada anotador se publican con el artículo.

Lo que ya ha ocurrido y también se declara: al probar las herramientas, A1 vio tablas por sistema calculadas sobre las imágenes del piloto, con sus propias respuestas y un segundo anotador sintético. Las imágenes del piloto no entran en los resultados y son distintas de las del estudio.

Lo que no se puede descartar: que los anotadores compartan una idea de qué es plausible que otras personas no tendrían. Afecta a los valores absolutos más que a las comparaciones entre sistemas.

Requisitos: leer inglés con soltura, porque los nombres y las descripciones de los sonidos y las etiquetas de lugar están en inglés. No hace falta formación en audio: se pregunta por plausibilidad cotidiana.

En el artículo se cuenta todo lo anterior: cuántos son, cuáles son autores y qué sabía cada uno, cuántas imágenes hizo cada uno y cuántas imágenes tienen tres valoraciones, su formación para la tarea (la guía y el piloto), el tiempo por imagen y el acuerdo.

### Repartir

A cada anotador se le entrega una carpeta con la página del piloto, su página del estudio y la carpeta `images/` al lado, tal como salen. Para sacarlas del contenedor se empaquetan sin las claves:

```bash
cd outputs/plausibility_v2
python -m zipfile -c paquete_anotadores.zip annotate_pilot.html annotate_main.html images
python -m zipfile -c paquete_anotadores_plus.zip annotate_pilot.html annotate_main_plus.html images
python -m zipfile -c paquete_anotadores_plus_parte1.zip annotate_pilot.html annotate_main_plus_part1.html images
python -m zipfile -c paquete_anotadores_plus_parte2.zip annotate_pilot.html annotate_main_plus_part2.html images
```

| Anotador | Paquete | Página del estudio |
| --- | --- | --- |
| A1 | `paquete_anotadores_plus.zip` | `annotate_main_plus.html` |
| A2 | `paquete_anotadores.zip` | `annotate_main.html` |
| A3 | `paquete_anotadores_plus_parte1.zip` | `annotate_main_plus_part1.html` |
| A4 | `paquete_anotadores_plus_parte2.zip` | `annotate_main_plus_part2.html` |

Cada paquete lleva una sola página del estudio, para que nadie abra la que no es. Las imágenes son las mismas en todos: la ampliación no añade ninguna. El piloto es el mismo para los cuatro y no se amplía.

El paquete de una parte puede llevar la carpeta `images/` entera o solo las imágenes del piloto y de esa parte; la página usa únicamente las suyas. Ningún paquete lleva `key_*.json`.

El zip se descarga y se descomprime en el ordenador del anotador. La página se abre desde ahí con doble clic, en un navegador de escritorio (Chrome, Edge o Firefox); no necesita instalación ni conexión. La dirección del navegador tiene que empezar por `file:///`.

No funciona abierta desde Jupyter ni desde dentro del zip. Jupyter aísla las páginas que sirve, y el navegador bloquea entonces el guardado del progreso y las descargas; la página lo detecta y lo avisa. Dentro del zip no encuentra las imágenes, y también lo avisa.

Cada anotador recibe un código (`A1`, `A2`, `A3`, `A4`) y lo usa siempre, en el piloto y en el estudio. La página baraja el orden de las imágenes y de los ítems con ese código, de modo que cada anotador ve un orden distinto y reproducible.

### Fases

La fase 1 no se cumplió: ver «Desviación del protocolo: el estudio se hizo sin piloto».

1. **Piloto.** Los cuatro anotadores hacen las 30 imágenes del piloto, cada uno por su cuenta. Se analiza con `--agreement-only`, se revisan juntos los desacuerdos y se ajusta esta guía si hace falta. Las respuestas del piloto no entran en los resultados. Es el único conjunto que valoran los cuatro, así que es también el único en que se puede comparar a A3 con A4.
2. **Estudio.** A1 y A2 hacen las 300 imágenes; A3, la parte 1; A4, la parte 2. Cada uno por su cuenta, sin comentar casos con los demás, y entrega su CSV. A3 y A4 siguen el orden de la página. Si se quiere mirar cómo va el acuerdo a mitad, también con `--agreement-only`.
3. **Análisis.** Cuando todos han terminado: acuerdo, consenso y métricas por sistema y por fuente de escena.

### Qué devuelve cada anotador

El botón «Descargar resultados» genera un CSV con una fila por respuesta. El nombre depende de la página:

| Anotador | Fichero del estudio |
| --- | --- |
| A1 | `plausibility_v2_main_plus_A1.csv` |
| A2 | `plausibility_v2_main_A2.csv` |
| A3 | `plausibility_v2_main_plus_part1_A3.csv` |
| A4 | `plausibility_v2_main_plus_part2_A4.csv` |

Las columnas son las mismas en todos:

| Columna | Contenido |
| --- | --- |
| `study_id`, `annotator` | Identificador del estudio y código del anotador. |
| `position` | Posición en que ese anotador vio la imagen. |
| `image_id` | Imagen. |
| `kind` | `scene`, `object` o `sound`. |
| `item_id`, `item_name` | Etiqueta de escena, término visual, o identificador y nombre del nodo AudioSet. |
| `answer` | Lugar: `yes`, `partly`, `no`. Objetos: `yes`, `no`, `unsure`. Sonidos: `1` Sí, `2` Posible, `3` Improbable, `4` No. |
| `reason` | Solo en sonidos con `3` o `4`: `absent`, `inactive`, `place`, `other`. |
| `image_seconds`, `image_done` | Tiempo acumulado en la imagen y si quedó completa. |

### Analizar

Los CSV que devuelven los anotadores se guardan en una carpeta (por ejemplo `outputs/plausibility_v2/results/`) y se analizan con la clave. Los ficheros se pasan por nombre, para que no entre ninguno de prueba.

El piloto, y cualquier comprobación mientras se anota, solo con el acuerdo:

```bash
python -m scripts.evaluation.analyze_plausibility \
  --annotations outputs/plausibility_v2/results/plausibility_v2_pilot_A1.csv \
                outputs/plausibility_v2/results/plausibility_v2_pilot_A2.csv \
                outputs/plausibility_v2/results/plausibility_v2_pilot_A3.csv \
                outputs/plausibility_v2/results/plausibility_v2_pilot_A4.csv \
  --key outputs/plausibility_v2/key_pilot.json \
  --agreement-only \
  --output-dir outputs/plausibility_v2/analysis_pilot
```

Con `--agreement-only` salen la tabla de anotadores, el acuerdo y `disagreements.csv`, que para los sonidos lleva también el motivo que dio cada uno. No se calcula nada que dependa de qué sistema propuso cada ítem.

Mientras se anota el estudio, la misma comprobación se hace con los ficheros que haya y `--key outputs/plausibility_v2/key_main_plus.json`.

El estudio se analiza cuando todos han terminado. Los ficheros de las partes se pasan junto a los demás; la clave es siempre `key_main_plus.json`, también para el fichero de A2. Con la clave original el análisis se detiene, porque encuentra ítems que esa clave no conoce.

```bash
python -m scripts.evaluation.analyze_plausibility \
  --annotations outputs/plausibility_v2/results/plausibility_v2_main_plus_A1.csv \
                outputs/plausibility_v2/results/plausibility_v2_main_A2.csv \
                outputs/plausibility_v2/results/plausibility_v2_main_plus_part1_A3.csv \
                outputs/plausibility_v2/results/plausibility_v2_main_plus_part2_A4.csv \
  --key outputs/plausibility_v2/key_main_plus.json \
  --per-image outputs/final_metrics/stats_3000/audioset_per_image.csv \
  --scene-per-image outputs/final_metrics/stats_3000/scene_per_image.csv \
  --output-dir outputs/plausibility_v2/analysis_main
```

Se ejecuta varias veces, cada una en su carpeta de salida. La lista se fija antes de anotar:

1. Tal cual: los cuatro ficheros, mayoría de las valoraciones de cada ítem y `--ties negative`. Es el resultado principal.
2. Sin A1: los ficheros de A2, A3 y A4. Los sonidos añadidos se quedan entonces con una sola valoración, así que la tabla de los sistemas externos se saca con `--min-ratings-extra 1`: es el juicio de un anotador que no conoce el diseño.
3. Solo A1 y A2, con `--ties negative` y con `--ties positive`. Son las dos cotas de cómo resolver sus desacuerdos. Aquí los sistemas externos no se leen: A2 no juzgó los sonidos añadidos.
4. El principal con `--ties positive`: da la otra lectura de los sonidos añadidos en que A1 y el anotador de la parte no coinciden y, si A3 o A4 no completaron su parte, también la de las imágenes que quedaron con dos valoraciones. En ese caso se ejecuta además con `--min-annotators 3`, que deja únicamente las imágenes con tres valoraciones.

Cómo decide el análisis:

- Solo cuentan las imágenes que el anotador dejó completas.
- Una imagen entra en el consenso cuando la completaron al menos `--min-annotators` anotadores (2 por defecto; con `1` se pueden mirar los resultados de un solo anotador). El resumen dice cuántas imágenes tienen dos valoraciones y cuántas tres.
- El consenso de cada ítem es la mayoría estricta de las valoraciones que tiene. Con tres no hay empates. Con dos, un empate es un desacuerdo y se resuelve con `--ties`: `negative` (por defecto) lo cuenta como no plausible, no presente o no correcto; `positive`, como lo contrario. El resumen dice cuántos hubo.
- «Plausible» se lee de dos maneras y se calculan las dos: amplia («Sí» o «Posible») y estricta (solo «Sí»). La amplia es la principal, porque la tarea es proponer sonidos plausibles, no sonidos seguros.
- Una etiqueta de escena es correcta en la lectura estricta con «Sí» y en la amplia también con «En parte».
- Si un sistema no tiene predicción para una imagen (ejecución fallida), esa imagen no cuenta para él. Las comparaciones entre dos sistemas usan las imágenes en que ambos tienen predicción.
- Con la clave ampliada, los sonidos y términos añadidos se dejan fuera de todo lo anterior: del acuerdo, del pool, de las métricas de los ocho sistemas y de sus comparaciones. Se resumen aparte. Un ítem añadido se da por juzgado con `--min-ratings-extra` valoraciones o más (2 por defecto) y se resuelve con la misma regla de mayoría y de empate.

Escribe en `--output-dir`:

| Fichero | Contenido |
| --- | --- |
| `summary.md` | Todas las tablas. |
| `annotators.csv` | Imágenes completadas, tiempo y distribución de respuestas de cada anotador. |
| `agreement.csv` | Alfa de Krippendorff con su intervalo: sonidos (escala de cuatro niveles y sus dos lecturas binarias), objetos y etiquetas de escena. Con tres o más anotadores, también por pares, para los pares que comparten imágenes. |
| `items_consensus.csv` | Una fila por ítem, con la respuesta de cada anotador y el consenso. |
| `systems.csv` | Métricas por sistema con intervalos. Incluye `pseudo_reference` (la pseudo-referencia puntuada como un sistema más) y `random_baseline` (los sonidos al azar). |
| `comparisons.csv` | Diferencias pareadas entre sistemas. Por defecto, las mismas comparaciones que la evaluación automática; `--compare A:B` las sustituye. |
| `by_scene_group.csv` | Precisión, cobertura y F1 de cada sistema dentro de cada grupo de escena de los estratos, con el número de imágenes. |
| `scene_sources.csv` | Por fuente de escena: proporción de etiquetas juzgadas correctas, estricta y amplia, con intervalos. |
| `scene_comparisons.csv` | Diferencias pareadas entre fuentes de escena. |
| `scene_metric_vs_human.csv` | Solo con `--scene-per-image`: media de la métrica automática de escena cuando la etiqueta se juzgó correcta y cuando no, y AUC con intervalo. Un AUC de 0,5 significa que la métrica no distingue una etiqueta correcta de una incorrecta. |
| `reasons.csv` | Motivos de los sonidos predichos que se juzgaron no plausibles. |
| `nodes.csv` | Por nodo AudioSet: en cuántas imágenes estuvo en el pool y cuántas veces se juzgó plausible. |
| `rule_omissions.csv` | Por modelo y grupo (conservados, omitidos, añadidos): número de sonidos, proporción juzgada plausible con intervalo y motivos de los no plausibles. |
| `by_rule_type.csv` | Por sistema y tipo de regla (un término, alternativas, conjunción): número de sonidos y proporción juzgada plausible con intervalo. |
| `rule_differences.csv` | Los contrastes de los dos análisis anteriores: conservados − omitidos y un término − conjunción, con intervalo y la marca de los que tienen menos de 30 sonidos en un grupo. |
| `score_ranking.csv` | Solo con `--scores NOMBRE=fichero.npz`: para un sistema que puntúa todos los sonidos, el AUC por imagen de su puntuación entre los sonidos del pool juzgados plausibles y los no plausibles, con intervalo; con el pool entero y sin los sonidos aleatorios. |
| `disagreements.csv` | Ítems en que los anotadores no coinciden. Es lo que se revisa tras el piloto. Con `--agreement-only` no lleva los ítems añadidos. |
| `external_systems.csv` | Solo con la clave ampliada: una fila por sistema externo, con la proporción de sus nodos juzgados, su precisión con las dos cotas y los sonidos plausibles que propone dentro y fuera del pool. |
| `automatic_vs_human.csv` | Solo con `--per-image`: F1 contra pseudo-referencia y F1 contra el consenso humano por sistema, y su correlación por imagen. |

### Criterio para pasar del piloto al estudio

Se fija antes de ver los resultados, sobre el alfa de la lectura amplia de los sonidos, que es la principal, calculado con todos los anotadores que hicieron el piloto:

| Alfa | Qué se hace |
| --- | --- |
| 0,67 o más | Se pasa al estudio. La guía solo se toca para aclarar casos concretos. |
| Entre 0,50 y 0,67 | Se revisan los desacuerdos con los anotadores, se aclara la guía y se repite el piloto con imágenes nuevas. |
| Menos de 0,50 | La pregunta o la escala no funcionan. Se rediseñan antes de seguir. |

Krippendorff propone 0,80 como umbral de fiabilidad y 0,667 como mínimo para sacar conclusiones tentativas. Con 30 imágenes el intervalo del alfa es ancho, así que el valor se lee junto a su intervalo. El alfa de objetos y el de etiquetas de escena se miran igual, pero no deciden: si salen bajos, se aclara su parte de la guía.

Con más de dos anotadores la tabla de acuerdo trae también el alfa de cada par. Si el alfa conjunto no llega a 0,67 pero sí llega al quitar a un anotador (se comprueba pasando solo los ficheros de los demás), el piloto lo repite solo ese anotador, después de revisar con él sus desacuerdos. Los demás pasan al estudio.

### Desviación del protocolo: el estudio se hizo sin piloto

Anotado el 18 de diciembre de 2026, con el fichero completo de A2 recibido y antes de calcular ningún acuerdo. Los apartados anteriores se dejan como estaban, para que conste lo que se había previsto.

**Qué pasó.** Los anotadores pasaron directamente al estudio. A2, A3 y A4 no hicieron las 30 imágenes del piloto, así que el criterio del apartado anterior no se evaluó y no hubo revisión conjunta de los desacuerdos. A1 había anotado el piloto el 19 de noviembre, al probar las herramientas.

**Qué cambia.**

- La guía de la Parte 2 queda congelada en la versión que se entregó. No se toca mientras dure la anotación.
- El acuerdo se mide sobre las 300 imágenes del estudio, con las mismas medidas.
- El umbral de 0,67 deja de ser un criterio de paso y se convierte en un criterio de lectura. Se aplica al alfa de la lectura amplia de los sonidos, con todos los anotadores. Con 0,67 o más, los resultados se interpretan. Por debajo, se reportan con su acuerdo y no se saca de ellos ninguna conclusión. No hay segunda ronda: la anotación no se repite.
- No se excluye a ningún anotador del resultado principal. El acuerdo por pares se reporta, y las variantes ya fijadas en «Analizar» siguen igual.
- Mientras A1 no haya entregado su fichero completo, no se ejecuta ningún análisis con sus respuestas, porque es quien coordina el estudio. Del acuerdo entre los demás anotadores solo se le comunica el valor del alfa, no la lista de desacuerdos ni la distribución de respuestas de nadie.

**Qué se pierde.**

- La ronda de aclaración de la guía, y la posibilidad de que un anotador que se aparte de los demás repita el piloto.
- La comparación entre el acuerdo del piloto, que los cuatro habrían anotado con la misma página, y el del estudio. Era la comprobación parcial del efecto de anotar con la página original (A2) o con la ampliada (los demás).
- Una medida del acuerdo entre A3 y A4, que en el estudio no comparten imágenes.

**Qué se cuenta en el artículo.** Que no hubo piloto ni ronda de calibración y que la formación de los anotadores fue solo la guía; el acuerdo medido sobre el estudio, global y por pares; y la regla de lectura anterior, con la fecha en que se fijó.

### Resultado del acuerdo y análisis añadido: cuatro lecturas

Anotado el 20 de diciembre de 2026. En ese momento se conocían el acuerdo entre A1 y A2 y su diagnóstico. No se había calculado ninguna tabla por sistema y la clave no había salido del contenedor.

**Acuerdo.** A1 y A2 terminaron las 300 imágenes. No hay ficheros de A3 ni de A4, y el corte de datos del artículo es este. El alfa de la lectura amplia de los sonidos es 0,412 [0,365, 0,457]: el criterio de lectura no se cumple. El de la presencia de objetos es 0,803 [0,777, 0,828]. En los sonidos el desacuerdo va en una dirección: de los 982 en que no coinciden, 926 son plausibles solo para A2.

**Qué se mantiene.** La regla: el análisis de consenso previsto se reporta con su acuerdo y no se concluye nada de él. No se recodifica a ningún anotador, no se quita ningún ítem y no se cambia la medida de acuerdo.

**Qué se añade.** Un análisis de sensibilidad, decidido después de ver el acuerdo, que se presenta como exploratorio. La pregunta deja de ser cuánto de lo que propone cada sistema es plausible y pasa a ser si las comparaciones entre sistemas dependen del criterio con que se juzga. El mismo análisis se ejecuta con cuatro lecturas de las anotaciones:

| Lectura | Qué cuenta como plausible, presente o correcto | Cómo se ejecuta |
| --- | --- | --- |
| `A1` | Lo que dice A1 | Solo su fichero, con `--min-annotators 1 --min-ratings-extra 1` |
| `A2` | Lo que dice A2 | Solo su fichero, con `--min-annotators 1` |
| `ambos` | Lo que dicen los dos | Los dos ficheros, con `--ties negative` |
| `alguno` | Lo que dice al menos uno | Los dos ficheros, con `--ties positive` |

`ambos` y `alguno` son las dos reglas de empate que ya estaban previstas. Cualquier forma de resolver los desacuerdos de A1 y A2, ítem a ítem, da un resultado entre las dos.

**Qué se compara.** Los contrastes que el análisis ya tenía fijados, sin añadir ninguno: las ocho comparaciones pareadas entre sistemas, las comparaciones entre fuentes de escena y los contrastes de los dos análisis secundarios (conservados − omitidos; un término − conjunción). Los reúne `compare_plausibility_readings.py`, que solo lee las cuatro carpetas de salida.

**Regla de lectura, fijada antes de ver ninguna tabla por sistema.** Cada contraste queda en una de cuatro clases:

- **Robusto:** el mismo signo en las cuatro lecturas, y el intervalo excluye el cero en las cuatro.
- **Misma dirección:** el mismo signo en las cuatro, pero algún intervalo incluye el cero.
- **Depende del criterio:** el signo cambia entre lecturas.
- **No se interpreta:** falta en alguna lectura, o algún grupo tiene menos de 30 sonidos en alguna.

Solo de los contrastes robustos se dice que no dependen de quién juzga. La lectura amplia de «plausible» sigue siendo la principal. Los niveles absolutos, como la precisión de cada sistema, se dan en las cuatro lecturas y no se interpretan. Los intervalos no llevan corrección por multiplicidad: la clasificación es descriptiva y se reporta cuántos contrastes caen en cada clase.

Se reporta además la tau-b de Kendall entre el orden en que A1 y A2 ponen los ocho sistemas, en precisión, cobertura, fidelidad de la evidencia y F1.

**Sistemas externos.** Sus sonidos añadidos solo los valoró A1. Se reportan en la lectura `A1`, como el juicio de un solo anotador, que además conoce el diseño. En las otras tres quedan sin juzgar y entran en las cotas. No entran en la regla de las cuatro lecturas.

**Qué no dice este análisis.** No mide la fiabilidad ni la sustituye. Cada lectura individual es el juicio de una persona. Que un contraste sea robusto dice que A1 y A2 coinciden en su dirección, no que haya una referencia fiable de plausibilidad.

**Cegado.** A partir de aquí A1 ve tablas por sistema, y no anota en ninguna ronda posterior. Si llega el fichero de A3, se analiza aparte, y A3 sigue sin conocer el diseño ni los resultados.

### Enmienda: se espera a A3 y A4 hasta el 26 de diciembre

Anotado el 21 de diciembre de 2026, después de ver los resultados de A1 y A2 y antes de recibir ningún fichero de A3 o de A4.

**Qué cambia.** El apartado anterior daba por cerrado el corte de datos y mandaba analizar aparte lo que llegara después. El corte se deja abierto hasta el 26 de diciembre de 2026 para los ficheros de A3 y de A4. Lo que llegue hasta ese día entra en el artículo. Si no llega nada, el estudio queda como estaba el 20 de diciembre.

**Por qué hay que declararlo.** La decisión de esperar se tomó conociendo los resultados de A1 y A2. A3 y A4 no conocen el diseño ni esos resultados, y no se les cuentan hasta que entreguen.

**Cómo se usan sus ficheros, fijado antes de recibirlos.**

- Se ejecuta el análisis previsto desde el principio: todos los ficheros, mayoría de las valoraciones que tenga cada ítem y `--ties negative`. Las imágenes sin tercera valoración se quedan con dos.
- Vale la misma regla de lectura: alfa de la lectura amplia de los sonidos con todos los anotadores. Con 0,67 o más, los resultados se interpretan; por debajo, se reportan y no se concluye nada.
- La variante «sin A1», que ya estaba prevista, es el consenso de los anotadores que no conocen el diseño (A2 con A3 o con A4), sobre las imágenes que A3 o A4 hayan completado. Se lee con su propio alfa y con el mismo umbral. Esta regla es nueva y se fija conociendo el acuerdo entre A1 y A2.
- El acuerdo por pares se reporta. Dice si un segundo anotador que no conoce el diseño coincide más con A2 o con A1.
- Los sonidos añadidos para los sistemas externos pasan a tener dos valoraciones en las imágenes de A3 y A4, y se puntúan con la regla original.
- El análisis de las cuatro lecturas del 20 de diciembre se reporta como se hizo, con A1 y A2. No se repite con otras lecturas.
- No se excluye a nadie y valen los ficheros parciales: quien no termine entrega lo que tenga, anotado en el orden de la página.

**El AUC del baseline zero-shot.** Estaba previsto desde antes de anotar (apartado «Sistemas que no están en el pool») y faltaba la opción que lo calcula. Se programó el 21 de diciembre (`--scores`) con la definición ya fijada: por imagen, AUC de la puntuación entre los sonidos del pool original juzgados plausibles y los juzgados no plausibles, en la lectura amplia; media sobre las imágenes que tienen de los dos; intervalo por bootstrap sobre imágenes. Lo que se concreta aquí, antes de calcularlo con datos del estudio:

- Se calcula en las cuatro lecturas del 20 de diciembre y, si llegan ficheros de A3 o A4, en el análisis previsto.
- Se da también sin los sonidos aleatorios, que son negativos fáciles. La cifra principal es la del pool entero, que es la que estaba fijada.
- El sistema ordena por encima del azar en una lectura si el intervalo excluye 0,5. Se dice que no depende de quién juzga solo si lo excluye en las cuatro.
- Mide cómo ordena candidatos que propusieron otros, no lo que propondría él.

### Qué se reporta

Los resultados principales se fijan antes de anotar:

1. Precisión validada por humanos de cada sistema, con la lectura amplia.
2. Cobertura sobre el pool, que equivale a contar los sonidos plausibles que encuentra cada sistema por imagen.
3. Fidelidad de la evidencia.
4. Proporción de etiquetas de escena correctas por fuente.

El F1 contra el consenso humano se reporta como resumen, no como resultado principal. Premia a los sistemas que proponen más sonidos: los sonidos plausibles que solo propone uno entran en el pool y cuentan como fallos de cobertura de los demás. Tampoco es comparable en valor absoluto con el F1 contra pseudo-referencia, porque el conjunto de referencia es otro.

Lista completa:

- F1 contra el consenso humano: media por imagen del F1 entre los nodos predichos y los sonidos del pool juzgados plausibles, con la misma convención que la métrica automática (predicción y referencia vacías cuentan 1).
- Precisión validada por humanos de cada sistema: proporción de sus nodos juzgados plausibles, con la lectura amplia y con la estricta.
- Cobertura: proporción de los sonidos plausibles del pool que cada sistema recupera. El pool solo contiene lo que propuso algún sistema o la pseudo-referencia, así que es una cota superior de la cobertura real y hay que decirlo.
- Abstención: en las imágenes donde ningún sonido del pool se juzgó plausible, proporción en que el sistema no predice nada.
- Fidelidad de la evidencia: proporción de nodos cuyos términos citados se ven en la imagen.
- Origen de los errores: cruce entre evidencia vista y sonido plausible. Separa los errores de percepción (el objeto citado no está en la imagen) de las reglas que sobregeneran (el objeto está, pero el sonido no es plausible).
- Validez de la pseudo-referencia: proporción de sus nodos juzgados plausibles, y correlación por imagen entre el F1 contra pseudo-referencia y el F1 contra el juicio humano.
- Escena: proporción de etiquetas juzgadas correctas por fuente (Places365 y VLM), con diferencias pareadas, y si la métrica automática de escena separa las etiquetas correctas de las incorrectas.
- Desglose por grupo de escena, diciendo cuántas imágenes tiene cada grupo.
- Motivos de implausibilidad por sistema y por nodo (fuente ausente, inactiva, lugar).
- Plausibilidad de los nodos de regla que el MLLM conserva frente a los que omite, y precisión por tipo de regla: dos análisis secundarios, definidos más abajo.
- Línea base: tasa de plausibilidad de los sonidos aleatorios.
- Cuántas imágenes tienen tres valoraciones y cuántas dos.
- Todo lo anterior sin A1, y solo con A1 y A2 bajo las dos reglas de empate.

**Sistemas que no están en el pool.** El pool del estudio es el de los ocho sistemas de `DEFAULT_SYSTEMS`. El artículo reporta además cuatro sistemas que no contribuyeron a él: el MLLM que elige los nodos viendo la imagen, con los dos modelos, y el baseline zero-shot de similitud imagen–texto, en sus dos puntos de operación. Los sonidos que solo proponen ellos se añadieron a las páginas de A1, A3 y A4 (apartado «Ampliar las páginas»), así que tienen dos valoraciones y no tres. Regla, fijada antes de anotar:

- Se da la proporción de sus nodos que están juzgados. Si A3 y A4 completan su parte, son todos.
- Su precisión se reporta sobre los nodos juzgados, con la lectura amplia y la estricta. Si queda alguno sin juzgar, junto a sus dos cotas: la inferior cuenta los no juzgados como no plausibles y la superior como plausibles.
- Su cobertura se mide sobre los sonidos plausibles del pool original, el mismo denominador que usan los ocho sistemas. Aparte se cuenta cuántos sonidos plausibles propone por imagen que el pool no tenía.
- Su precisión se lee junto a la de los ocho sistemas, pero no es la misma medida: en los sonidos añadidos sale de dos valoraciones con la regla conservadora, y en los demás, de la mayoría de tres. La regla conservadora juega en contra de los sistemas externos. Se reporta también con `--ties positive`, y con `--min-ratings-extra 1` sin A1.
- No entran en las comparaciones pareadas del estudio ni en el F1 contra el consenso humano.
- Los sonidos añadidos que se juzgan plausibles no se suman al pool: la cobertura de los ocho sistemas no cambia por haber evaluado más sistemas después.
- Para el baseline zero-shot, que puntúa todos los nodos, se reporta además el AUC de su puntuación sobre los sonidos del pool original, que tienen tres valoraciones: por imagen, entre los sonidos plausibles y los no plausibles (lectura amplia), promediado sobre las imágenes que tienen de los dos, con intervalo por bootstrap sobre imágenes. Mide si ordena bien candidatos ajenos, no lo que propondría por sí mismo.

Un sistema que se evalúe cuando la anotación ya esté en marcha no se puede añadir así. Para él vale la regla sin ampliación: proporción de nodos juzgados, precisión sobre los juzgados con sus dos cotas, y fuera de las comparaciones.

**Dos análisis secundarios.** Se fijaron el 11 de diciembre de 2026, antes de recibir ningún fichero de anotación del estudio. Usan las mismas anotaciones: no añaden ítems ni trabajo. No cambian los cuatro resultados principales y se ejecutan en todas las variantes de la lista de análisis.

*Reglas que el MLLM conserva y reglas que omite.* La evaluación automática muestra que el modelo, con la tabla delante, no devuelve todas las reglas que se cumplen. No puede decir si lo que deja fuera es peor que lo que conserva.

- Para cada modelo se comparan dos sistemas del pool que parten de los mismos términos visuales: las reglas ejecutadas en código (`gemma_deterministic`, `qwen_deterministic`), que devuelven un nodo por cada regla que los términos cumplen, y las reglas ejecutadas por el modelo (`gemma_vlm_rules`, `qwen_vlm_rules`).
- En las imágenes en que los dos tienen predicción, los nodos de las reglas en código se parten en **conservados** (el modelo también los devolvió) y **omitidos** (no los devolvió). Todos están en el pool y tienen juicio. Aparte se cuentan los **añadidos**: nodos que el modelo devolvió sin que su regla se cumpla.
- Medida: proporción de nodos juzgados plausibles en cada grupo, como cociente de sumas sobre imágenes, con intervalo por bootstrap sobre imágenes. La lectura amplia es la principal; se da también la estricta.
- Contraste: la diferencia conservados − omitidos, una por modelo, con su intervalo. Los dos grupos se remuestrean con las mismas imágenes.
- Cómo se lee, decidido de antemano. Diferencia positiva con un intervalo que excluye el cero: el modelo deja fuera sobre todo sonidos menos plausibles, la omisión es selectiva. Intervalo que incluye el cero: no hay evidencia de que lo sea, y la omisión se lee como reglas sin ejecutar. Diferencia negativa: deja fuera sonidos más plausibles que los que conserva.
- Se da además lo mismo solo con los nodos cuya evidencia citada se juzgó presente, que separa el error de percepción del de la regla, y los motivos de los nodos no plausibles de cada grupo.
- Lo que no dice: por qué el modelo omite una regla. Los dos grupos tienen mezclas distintas de reglas, así que la diferencia describe los sonidos y no prueba que el modelo valore la plausibilidad.
- Los nodos se toman como quedaron guardados. Los cinco que el validador guardó como otro sonido en estas 300 imágenes (cuatro de Qwen, uno de Gemma) no se corrigen.

*Precisión por tipo de regla.* Cada nodo tiene una sola regla. Su tipo es la forma de esa regla tal como la ejecuta el repositorio (`metrics/audioset_leaf_vocab.py`, con los alias de términos): **un término** (199 reglas), **alternativas** (uno de varios términos, 27) o **conjunción** (dos o tres condiciones a la vez, 14).

- Medida: proporción de nodos juzgados plausibles en cada tipo, con intervalo por bootstrap sobre imágenes; lectura amplia y estricta.
- Filas: cada uno de los ocho sistemas, la pseudo-referencia y el conjunto de sonidos propuestos (cada sonido que algún sistema o la pseudo-referencia propuso para una imagen, contado una vez; no entran los aleatorios).
- La fila de la pseudo-referencia es la que aísla la tabla: sus términos vienen de las anotaciones de Visual Genome y no de un sistema. En la generación libre los nodos no salen de reglas, y el tipo es solo una propiedad del nodo.
- Para los sistemas que citan evidencia se da también solo con los nodos cuya evidencia se juzgó presente.
- Contraste: la diferencia un término − conjunción, con su intervalo, en cada fila.
- **Un tipo con menos de 30 sonidos en una fila se reporta con su recuento y no se interpreta.** El pool del estudio tiene 2.808 sonidos de reglas de un término, 654 de alternativas y 159 de conjunción (12 nodos distintos, en 119 imágenes), aleatorios incluidos; cada sistema tendrá menos.

Fuera de la diferencia conservados − omitidos en la lectura amplia, las cifras de estos dos análisis son descriptivas. No llevan p ni corrección por multiplicidad.

Los intervalos de confianza se calculan remuestreando imágenes, no juicios, porque los ítems de una misma imagen no son independientes.

## Parte 2. Guía para anotadores

Gracias por participar. Vas a ver fotografías y, para cada una, unas etiquetas de lugar, una lista de objetos y una lista de sonidos. No hay respuestas correctas ni preguntas trampa: interesa tu juicio.

### Antes de empezar

- Usa un ordenador, no el móvil, con el navegador Chrome, Edge o Firefox.
- Descomprime el paquete y abre con doble clic el fichero `annotate_pilot.html` o, para el estudio, el otro fichero `annotate_…html` de tu paquete. La carpeta `images` tiene que estar junto al fichero.
- Escribe el código que te han dado y úsalo siempre.
- Haz las imágenes en el orden en que aparecen, sin saltarte ninguna. Si no puedes llegar al final, avisa a quien coordina y envía lo que tengas: cuentan las imágenes que dejaste completas.
- Puedes dejarlo y seguir otro día en el mismo navegador: el progreso se guarda solo. Al terminar cada sesión pulsa «Copia de seguridad» y conserva el fichero, por si acaso.
- Reserva sesiones de no más de una hora. Si te cansas, para.

### Tarea 1: lugar

Verás una o varias etiquetas de tipo de lugar, en inglés (por ejemplo «kitchen» o «street»). Para cada una, indica si describe el lugar de la foto.

- **Sí:** es ese tipo de lugar.
- **En parte:** se le parece, o solo describe una parte de la foto. Por ejemplo, «restaurant» para la cocina de un restaurante, o «forest path» para un bosque sin camino.
- **No:** es otro tipo de lugar.

Juzga cada etiqueta por separado: puede haber varias correctas, o ninguna. Si no conoces una palabra, búscala; si aun así no sabes qué lugar es, responde lo que mejor refleje tu duda.

### Tarea 2: objetos

Para cada objeto de la lista, indica si **se ve** en la imagen.

- **Sí:** se ve, aunque sea pequeño o esté parcialmente tapado.
- **No:** no aparece.
- **Dudoso:** no se distingue bien, o no sabes si lo que ves cuenta como ese objeto.

No importa si el objeto es relevante o no; solo si está.

### Tarea 3: sonidos

Imagina que alguien graba unos 10 segundos de audio **en el lugar y en el momento de la foto**. Para cada sonido de la lista, ¿se oiría en esa grabación?

| Respuesta | Cuándo |
| --- | --- |
| **Sí** | Casi seguro que se oiría. La fuente está en la imagen y está sonando o haciendo lo que produce ese sonido. |
| **Posible** | Podría oírse, pero la imagen no lo asegura. La fuente está y podría estar sonando. |
| **Improbable** | Hay algo relacionado, pero no parece que esté sonando en ese momento. |
| **No** | Nada en la imagen puede producirlo, o no encaja con el lugar. |

Si eliges «Improbable» o «No», marca el motivo:

- **No hay fuente:** lo que produciría el sonido no aparece.
- **Fuente inactiva:** aparece, pero no está haciendo lo que suena.
- **No encaja con el lugar:** el sonido no corresponde a ese sitio o situación.
- **Otro:** cualquier otro motivo.

### Criterios

- **Juzga esta foto, no lo que suele pasar.** Que en las calles suela haber tráfico no basta: mira si en esta calle hay coches circulando.
- **Lo que cuenta es el momento de la foto.** Un coche aparcado no hace ruido de motor. Una persona con la boca cerrada que mira a cámara no está hablando.
- **La fuente puede estar fuera de plano si la escena lo deja claro.** En una foto tomada desde dentro de un tren en marcha, el ruido del tren se oiría aunque no se vea el tren entero.
- **Los sonidos son específicos.** «Car alarm» es la alarma de un coche, no cualquier sonido de coche. Lee la descripción que hay debajo del nombre.
- **Si dudas entre dos respuestas, elige la del medio que mejor refleje tu duda.** «Posible» e «Improbable» están para eso.
- **No intentes adivinar qué se espera.** Algunos sonidos de la lista no tienen nada que ver con la imagen; es normal responder «No» muchas veces.

### Ejemplos

| En la imagen | Sonido | Respuesta razonable |
| --- | --- | --- |
| Un perro ladrando a otro, con la boca abierta | Bark | Sí |
| Un perro tumbado, dormido | Bark | Improbable, fuente inactiva |
| Dos personas conversando en una mesa | Male speech, man speaking | Sí, si al menos una es un hombre |
| Un hombre posando solo ante un monumento | Male speech, man speaking | Posible o Improbable, según lo que sugiera la escena |
| Un coche aparcado en una calle vacía | Car alarm | Improbable, fuente inactiva |
| Un coche aparcado en una calle vacía | Engine starting | Improbable, fuente inactiva |
| Una cocina sin nadie | Dishes, pots, and pans | Improbable, fuente inactiva |
| Una playa sin vehículos | Traffic noise, roadway noise | No, no hay fuente |
| Árboles en un día claramente ventoso | Rustling leaves | Sí |
| Árboles en una foto sin indicios de viento | Rustling leaves | Posible |

Son orientativos. Si tu juicio en un caso concreto es otro, vale el tuyo.

### Al terminar

Pulsa «Descargar resultados» y envía el fichero `.csv` a quien coordina el estudio. Durante el estudio principal, no comentes casos concretos con otros anotadores.
