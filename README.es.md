# pitch-replay

[English](README.md) · **Español**

Una repetición interactiva de fútbol a partir de datos de tracking: puntos en
movimiento sobre un campo con antialiasing, posesión y recuento de pases,
estelas, mapas de calor, forma del equipo, y velocidad y distancia por track.
El mismo renderizador alimenta la ventana y la exportación a MP4 en 1080p. No
hace falta GPU, modelo entrenado ni vídeo para ver una repetición.
Para cualquier pregunta, escríbeme a: henrysujar@gmail.com

![Repetición de la demo sin conexión con control del espacio, líneas defensivas y etiquetas de velocidad](docs/images/demo.png)

## Inicio rápido en cinco minutos

Instala [uv](https://docs.astral.sh/uv/getting-started/installation/) y después:

```sh
git clone https://github.com/Sujar-Henry/pitch-replay.git
cd pitch-replay
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run --no-editable pitch-replay demo
```

La demo descarga diez segundos de datos de tracking abiertos de Metrica; si no
están disponibles, usa un clip sintético determinista. Usa `demo --offline`
para no usar la red en absoluto. El clip se guarda en `build/demo`. Se admite
Python 3.11+; 3.12 es el entorno de desarrollo probado. Las descargas y los
clips convertidos se guardan por defecto en caché en `~/.cache/pitch-replay`.
Define `PITCH_REPLAY_CACHE` con un directorio absoluto para cambiarlo. La caché
funciona desde cualquier directorio de trabajo; no se incluyen datos ni vídeos
de terceros. La demo sin conexión guioniza traspasos entre tres jugadores de
cada equipo para que cambien la posesión y el recuento de pases.

El feed abierto de SkillCorner incluye posiciones extrapoladas. kloppy 3.19
descarta sus indicadores de detección, así que `import_open_data` los
restaura a partir del archivo que kloppy ya tiene en caché antes de convertir
el clip, sin una segunda descarga. Cuando kloppy aporta los indicadores, se
omite la restauración. Las llamadas directas a `clip_from_kloppy` con datasets
de SkillCorner deben conservar `other_data["is_detected"]` de cada jugador y
`other_data["ball_is_detected"]` de cada frame; los datasets sin esa
procedencia de visibilidad se rechazan en lugar de tratarse como medidos.

## Comandos

```sh
uv run --no-editable pitch-replay demo --offline --no-view -o build/demo
uv run --no-editable pitch-replay import metrica --match-id 1 --start 0 --end 60 -o build/open
uv run --no-editable pitch-replay import skillcorner --match-id 1925299 --start 0 --end 60 -o build/open
uv run --no-editable pitch-replay view build/demo --control --lines --labels speed
uv run --no-editable pitch-replay stats build/demo
uv run --no-editable pitch-replay render build/demo -o build/demo.mp4 --trails --shape --control --lines --labels speed
uv run --no-editable pitch-replay render build/demo -o build/pitch.mp4 --size 1280x720 --start 1 --end 5 --heatmap home --no-hud --no-labels
```

La exportación de vídeo usa el wheel estándar de `imageio-ffmpeg` y el
ejecutable que incluye; no hace falta compilar ningún codificador.
`imageio_ffmpeg.get_ffmpeg_exe()` lo localiza y respeta `IMAGEIO_FFMPEG_EXE` si
proporcionas otro FFmpeg con `libx264`. El exportador no modifica el entorno ni
filtra ejecutables por licencia. La codificación usa H.264 (`libx264`), CRF 16,
preset medium, `yuv420p` y la tasa de frames del clip. Las dimensiones deben ser
positivas y pares. Las ventanas de importación y exportación incluyen el inicio
y excluyen el final, con segundos finitos no negativos y un final no anterior
al inicio; los límites que superan el clip se ajustan a su final. Las
exportaciones fallidas no dejan vídeo parcial y conservan cualquier destino que
ya existiera.

La regla de licencias es **ninguna dependencia de Python importada bajo
GPL/AGPL**. El wrapper de Python imageio-ffmpeg, con licencia BSD, ejecuta la
compilación GPL de FFmpeg incluida en el wheel como un programa independiente.
Quien redistribuya debe cumplir la licencia de ese ejecutable o aportar su
propia compilación con una licencia adecuada. Consulta las
[notas sobre dependencias](docs/dependencies.md) y las [licencias de FFmpeg](https://ffmpeg.org/legal.html).

## Controles de la ventana

| Tecla | Acción |
| --- | --- |
| Espacio | Pausar / reanudar |
| Izquierda / Derecha | Saltar −5 / +5 segundos |
| Arriba / Abajo | Más rápido / más lento: 0.25×, 0.5×, 1×, 2×, 4×, 8× |
| 1 / 2 / 3 / 4 | Fijar 0.5× / 1× / 2× / 4× |
| R | Reiniciar |
| L | Alternar etiquetas: ID de track / velocidad suavizada / ninguna |
| C | Activar/desactivar el control del espacio por jugador más cercano |
| D | Activar/desactivar las líneas defensivas |
| T | Activar/desactivar las estelas |
| H | Alternar mapa de calor: ninguno / local / visitante |
| S | Activar/desactivar la forma del equipo |
| I | Activar/desactivar el HUD |
| Clic izquierdo | Seleccionar un track; un clic en el campo vacío borra la selección |
| Esc | Salir |

Cambia el tamaño de la ventana para cambiar el tamaño del renderizado. La
reproducción se detiene en los extremos y se pausa en el último frame. Los
anillos huecos y atenuados indican posiciones no observadas.

## Cómo encaja todo

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/stack-dark.png">
  <img alt="Diagrama del stack: los datos de tracking abiertos pasan por kloppy a un Clip de pandas y después al renderizador Skia, que alimenta la ventana de pygame-ce y la exportación a MP4 con FFmpeg; el extra opcional extract convierte el vídeo en frames.parquet con OpenCV, RF-DETR sobre PyTorch, supervision ByteTrack y scikit-learn" src="docs/images/stack.png">
</picture>

Los importadores y la demo sintética producen un `Clip`: metadatos más una
tabla tipada de frames. Consulta [el contrato de tracking](docs/tracking-format.md)
para ver el esquema JSON/Parquet versionado, las coordenadas en metros con
origen en el centro, la semántica de visibilidad y los segmentos de plano. Las
estadísticas consumen el clip. `Renderer` dibuja una imagen RGB; pygame la
muestra y el exportador la envía por tubería a FFmpeg. Puedes sustituir un
importador o añadir un panel al renderizador sin meter modelos de vídeo en el
visor.

La cuota de posesión y el recuento de pases del HUD son totales acumulados
hasta el frame mostrado, incluido, y se precalculan para que el salto funcione
en ambos sentidos. Los porcentajes de posesión cuentan solo frames con
poseedor conocido; si todavía no hay datos de posesión se muestra un guion.
Los cambios de poseedor dentro del mismo equipo cuentan como pases, ignorando
los frames sin poseedor entre ellos; en fútbol sala se aplican filtros de
posesión y pases más estrictos ([detalles](docs/extract.md#futsal)). `stats` / `stats.summary()` siguen
informando de totales del clip completo. Los mapas de calor también cubren el
clip completo; la velocidad y la distancia del track seleccionado reflejan el
frame mostrado. Los contornos de equipo y las estelas usan muestras observadas
en frames utilizables, y las estelas se cortan en los huecos. Un clip sin
frames dibuja un campo vacío normal.

## Estadísticas posicionales

`view` y `render` aceptan `--control`, `--lines` y `--labels id|speed|off`;
`--no-labels` es un alias de `--labels off`. El HUD completo muestra
`SPACE (visible now)` y `SHAPE (now)` para el frame actual. El HUD compacto de
la vista lado a lado añade las cuotas de espacio cuando el control está
activado. `stats` imprime como JSON las medias de equipo del clip completo, los
recuentos de frames separados de forma (`frames_measured`), líneas
(`line_frames`) y espacio (`space_frames`), y la velocidad máxima suavizada y
el número de sprints por track; una sola línea en stderr indica si las
direcciones de ataque vienen de los metadatos, se han inferido o son
desconocidas. Las medidas no definidas aparecen como null en el JSON.

El control del espacio asigna cada celda visible de un metro al jugador
observado más cercano. Es un modelo de jugador más cercano, no un modelo
físico: se ignoran la aceleración, la orientación, la velocidad y el tiempo de
reacción. Necesita al menos tres jugadores observados por equipo. Los empates
exactos quedan sin asignar; las cuotas usan todas las celdas visibles, así que
pueden sumar menos del 100%. Los tintes de control pasan a cálido para el local
y frío para el visitante cuando los colores translúcidos de las equipaciones
se parecen demasiado; las muestras del HUD identifican la pareja. Las huellas
de cámara extraídas limitan el sombreado; si falta cobertura de cámara, el
control se oculta. El tracking abierto sin tabla de vista usa el campo completo
solo cuando `source_video` es null. Las carpetas extraídas antiguas con
`source_video` pero sin `view.parquet` tienen una cobertura desconocida: el
control y las líneas permanecen ocultos. Vuelve a extraerlas para obtener las
huellas de cámara.

La forma del equipo se calcula con los jugadores en plano (se muestra `n`): la
anchura es la extensión en y, la longitud es la extensión en x y el área es la
del contorno convexo. Deben quedar al menos cuatro jugadores. Cuando se conocen
las direcciones, el jugador más retrasado se excluye solo si está dentro de su
propia área y al menos tres metros por detrás del siguiente jugador. La
dirección es explícita en `home_attacks` o se infiere de la diferencia mediana
de la x media de cada equipo (al menos tres metros, con cuatro jugadores
observados por equipo). Cada ventana de 10 segundos con al menos 25 frames
válidos debe coincidir en signo y tener una separación mediana de al menos tres
metros. Un cambio de campo o una ventana ambigua deja la dirección como
desconocida. Las líneas inferidas llevan `*`, y ambos HUD indican
"direction inferred". Los equipos entremezclados pueden dejar la dirección como
desconocida.

La altura de la línea defensiva es la distancia del jugador más retrasado que
queda a su propia línea de gol. Las líneas se ocultan cuando la línea de atrás
puede estar fuera de plano: las vistas extraídas deben contener puntos cinco
metros por detrás de la línea candidata en ambas líneas de banda (0,5 m hacia
dentro de cada línea de banda). Con una cámara de retransmisión típica, las
líneas defensivas suelen ocultarse porque este margen trasero a lo ancho de
todo el campo queda fuera de plano. Este margen de visibilidad conservador es
una heurística, no la prueba de que todos los defensas sean visibles.
Una dirección desconocida también oculta las líneas. Indica
`extract --home-attacks left|right` cuando la conozcas; right significa que el
local ataca hacia +x. Una única dirección se aplica a todo el clip; divide los
clips en los cambios de campo.

Las etiquetas de velocidad muestran números enteros con una unidad `km/h` más
pequeña, en cian pálido por debajo del umbral de sprint y en ámbar a partir de
él. El HUD identifica el modo de etiqueta como `labels: speed (km/h)`. Las
velocidades salen del desplazamiento centrado en una ventana de 0,6 segundos,
y exigen que cada frame intermedio esté presente, observado y sea utilizable.
Los bordes de la ventana, los huecos, las velocidades por encima de 12 m/s
(9 m/s en fútbol sala) y las ventanas que contienen un salto más rápido en
0,2 segundos quedan en blanco. Los sprints unen las muestras por encima del umbral separadas
solo por velocidades desconocidas (NaN); cualquier velocidad medida por debajo
de 7 m/s corta una racha. Se necesita al menos un segundo de frames medidos por
encima del umbral; el tiempo desconocido no cuenta. El suavizado puede reducir
los arranques cortos y los giros bruscos. El número de sprints del track
seleccionado cubre el clip completo y se etiqueta como tal. Todas las
estadísticas nuevas usan solo observaciones de local y visitante; los
desconocidos, los árbitros, el balón y las posiciones arrastradas no aportan
nada.

## Límites

Las medidas cubren los tracks **mientras están en pantalla**, no un partido
completo ni el total de un jugador concreto. Las posiciones arrastradas se
dibujan atenuadas y no suman estadísticas. Los frames que faltan, los
segmentos de cámara inutilizables y los saltos inverosímiles no suman
velocidad ni distancia. Los frames vacíos y los clips sin balón siguen siendo
válidos; la posesión es desconocida cuando ningún jugador observado está cerca
de un balón observado. La heurística del jugador más cercano y el recuento
aproximado de pases por cambio de poseedor no son anotaciones de eventos
fiables. Un equipo necesita tres jugadores observados no colineales para
tener contorno.

El extractor opcional ya admite calibración asistida del campo, cortes de
plano, detección con RF-DETR, ByteTrack, colores de equipo, trayectorias del
balón y anotación del vídeo de origen. Usa un plano general continuo de la
cámara principal y comprueba el mapeo; no se implementa identificación por
nombre, fuera de juego ni reconocimiento de eventos.

## Extrae tu propio clip

```sh
uv pip install -e ".[dev,extract]"
uv run --no-editable --extra extract pitch-replay calibrate YOUR_CLIP.mp4 -o build/calibration.json
uv run --no-editable --extra extract pitch-replay extract YOUR_CLIP.mp4 -o build/tracking --calibration build/calibration.json
uv run --no-editable pitch-replay view build/tracking
uv run --no-editable --extra extract pitch-replay render build/tracking -o build/side.mp4 --side-by-side
```

Para fútbol sala, añade `--pitch futsal` (y `--pitch-size LENGTHxWIDTH` si la
pista no mide 40×20) a `calibrate`; la extracción, la repetición y las
estadísticas usarán entonces las marcas de fútbol sala. Consulta
[la guía paso a paso](docs/extract.md#futsal).

Usa tu propio vídeo; sus derechos son responsabilidad tuya. La línea de banda
lejana es y negativa, en la parte superior del campo renderizado; la cercana es
y positiva. Los anclajes de calibración son, por defecto, cada cuatro segundos.
[La guía paso a paso](docs/extract.md) explica los controles, la selección de
CPU/GPU, las cachés, los adaptadores de modelo opcionales y los límites.
La exportación lado a lado usa por defecto 3840×1080 y compone con numpy usando
la misma tubería estándar FFmpeg/libx264 que la exportación solo del campo.
Cada panel mide 1920×1080; las anotaciones del vídeo de origen se dibujan
después de redimensionar y el campo lleva un HUD compacto. Los colores de
visualización mantienen un contraste legible; los colores originales de las
equipaciones se quedan en los metadatos. Los puntos de calibración
precolocados requieren clics, ajustes finos o confirmación con Enter. La
validación geométrica rechaza ajustes degenerados o reflejados y un error
leave-one-out alto; los ajustes de cuatro puntos y la propagación en un solo
sentido informan de un error desconocido. Los segmentos inutilizables
distinguen los planos en los que la cámara mira a otro lado de la falta de
mapeo del campo. Los [ejemplos de extensión](docs/extending.md) cubren
detectores, mapeadores de campo, estadísticas y capas del renderizador.

## Licencia y resolución de problemas

El proyecto es MIT. Ni la instalación por defecto ni la de extract importan una
dependencia de Python GPL/AGPL. Se permite pygame-ce, que es LGPL; el
ejecutable GPL de FFmpeg se ejecuta como un programa independiente y tiene sus
propias obligaciones de redistribución. No se incluyen pesos de modelos ni
vídeos. Las [licencias de las dependencias](docs/dependencies.md) incluyen el
entorno opcional. Los adaptadores AGPL que instale el usuario son una opción
aparte que hay que activar explícitamente.

En algunas configuraciones de macOS los archivos de `.venv` están ocultos, así
que Python ignora el archivo `.pth` de una instalación editable y muestra
`No module named pitch_replay`. Ejecuta
`uv run --no-editable --extra extract ...` (omite `--extra extract` para el
visor). Pytest también define `pythonpath = ["src"]`. `uv run` sincroniza los
extras seleccionados; usa `--extra extract` o `--no-sync` después de instalar
las dependencias de extracción. Para ventanas sin pantalla define
`SDL_VIDEODRIVER=dummy`; la calibración interactiva sigue necesitando una
pantalla normal.

## Desarrollo

Ejecuta los tests desde la raíz del repositorio:

```sh
SDL_VIDEODRIVER=dummy uv run --no-editable --extra extract pytest -q
uv run --no-editable --extra extract pytest -m models -q
uv run --no-editable pytest -m network -q
```

El test de descarga en vivo usa una caché temporal nueva y está desactivado por
defecto; el test de presupuesto del renderizador se ejecuta por defecto (con
un margen del triple en `CI`). Los tests no necesitan pantalla. El desarrollo
usó kloppy 3.19.1, skia-python 144.1, pygame-ce 2.5.8 e imageio-ffmpeg 0.8.1;
las versiones resueltas están en `uv.lock`.

Las ejecuciones de desarrollo no editables vigilan `src/**/*.py` en la clave de
caché de build de uv, así que los cambios en el código fuente vuelven a
construir el wheel local. Si persiste una instalación antigua en caché, ejecuta
`uv pip install --refresh-package pitch-replay --reinstall-package pitch-replay ".[dev,extract]"`.
