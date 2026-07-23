# DailySignals

[English](#english) · [Español](#español)

---

## English

DailySignals is a personal learning repository for signals, systems, and digital
signal processing. It contains small experiments written in Python and MATLAB
that connect mathematical concepts with plots, discrete-time implementations,
and practical audio processing.

The repository follows topics commonly presented in *Signals and Systems* by
Oppenheim and in MIT OpenCourseWare material. Its purpose is practice,
exploration, and documenting the learning process rather than providing a
production-ready DSP library.

> **Project status:** active educational workspace. The scripts are independent
> experiments and some parameters and file paths are intentionally kept close to
> the code to make them easy to inspect and modify.

### Topics covered

- Continuous- and discrete-time signals.
- Sinusoids and complex exponentials.
- Unit steps and unit impulses.
- Time shifts and elementary signal operations.
- Linear time-invariant systems.
- Direct discrete convolution.
- Convolution applied to WAV audio.
- Impulse responses, echoes, and exponential decay.
- Fourier transforms and magnitude spectra.
- Basic low-pass and high-pass filtering.
- Lo-Fi audio processing with convolution and tape-like artifacts.
- First-order continuous-time systems through an RC circuit.

### Implementations

The repository is divided into two complementary groups of exercises.

#### Python experiments

| File | Purpose |
| --- | --- |
| `experiments/experiment0.py` | Generators for time vectors, sine waves, cosine waves, complex exponentials, and unit steps. |
| `experiments/experiment1.py` | Discrete-time sequences, exponential decay, and a direct indexed implementation of linear convolution. |
| `experiments/experiment2.py` | PCM WAV reading and writing, peak normalization, artificial impulse responses, and direct audio convolution. |
| `experiments/experiment3.py` | Complete Lo-Fi audio pipeline using FFT convolution, filtering, hiss, crackle, wow/flutter, dry/wet mixing, and plot generation. |
| `main.py` | Matplotlib animation that demonstrates convolution as shifting, multiplication, and accumulation over time. |

The early experiments favor explicit implementations over maximum performance.
For example, the direct convolution routines expose the summation process used
to calculate:

```text
y[n] = Σ x[k] h[n-k]
         k
```

This makes the code useful for studying the algorithm before replacing it with
optimized NumPy or SciPy operations.

#### MATLAB exercises

The `matlab/` directory contains short scripts exploring:

- Unit impulses and unit steps.
- Construction of signals from shifted steps and impulses.
- Continuous-time approximations of the Dirac impulse.
- Complex exponentials and beating.
- Frequency analysis with the FFT.
- Moving-average filtering.
- A first-order RC circuit in the time and frequency domains.

These scripts are designed to be opened, modified, and executed individually
from MATLAB. Some may also work in GNU Octave, but Octave compatibility is not
currently tested.

### Featured experiment: Lo-Fi convolution

`experiments/experiment3.py` is the most complete audio-processing example in
the repository. It reads an audio file, converts it to mono, processes up to the
first 45 seconds, and writes a transformed version to disk.

The processing pipeline is:

```text
Input audio
    │
    ├── stereo-to-mono conversion
    ├── high-pass cleanup
    ├── low-pass tone shaping
    │
    ├──────────────> dry signal ──────────────────────────┐
    │                                                     │
    └── FFT convolution with an artificial Lo-Fi IR       │
            ├── broadband hiss                            │
            ├── short vinyl-like crackles                 │
            └── wow and flutter modulation                │
                                  │                       │
                                  └── wet signal ─────────┤
                                                          │
                                               dry/wet mix
                                                          │
                                               peak normalization
                                                          │
                                                     WAV output
```

The artificial impulse response combines:

- A short pre-delay.
- An exponentially decaying noise tail.
- Several early reflections.
- Low-pass filtering for a darker tone.
- Energy normalization before convolution.

The final wet signal receives deterministic hiss and crackle using seeded random
generators. Wow and flutter are simulated with a modulated fractional-delay
read position and linear interpolation.

### Generated visualizations

The Lo-Fi experiment saves time-domain waveforms and frequency-domain magnitude
spectra for the principal stages:

- Original input.
- Filtered dry signal.
- Artificial impulse response.
- Convolved wet signal.
- Final mixed output.

The generated PNG files are stored in `plots/`. Spectra use a Hann window and a
real FFT, and their magnitude is displayed in decibels.

### Requirements

#### Python

- Python 3.10 or newer.
- NumPy.
- SciPy.
- SoundFile.
- librosa.
- Matplotlib.

Python 3.10+ is required because some scripts use modern union type syntax such
as `float | None`. The standard-library `wave` module is used for the manual PCM
WAV examples.

#### MATLAB

- MATLAB for the `.m` exercises.
- No additional MATLAB toolboxes are currently declared as requirements.

### Python setup

Clone the repository and move into it:

```bash
git clone <repository-url>
cd dailysignals
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install numpy scipy soundfile librosa matplotlib
```

Verify the environment:

```bash
python -c "import numpy, scipy, soundfile, librosa, matplotlib; print('Environment ready')"
```

Dependencies are not pinned yet, so exact reproducibility across time is not
guaranteed. Adding a `requirements.txt` or `pyproject.toml` is a future project
improvement.

### Running the experiments

Run commands from the repository root so that relative input and output paths
resolve correctly.

#### Lo-Fi audio pipeline

```bash
python experiments/experiment3.py
```

The current script reads:

```text
wavs/experiment3/jwusedto.wav
```

and writes:

```text
wavs/experiment3/usedto_convolved.wav
```

It also regenerates the images in `plots/`. Existing files with the same names
may be overwritten.

The bundled input is used only as an experimental source. When adapting the
project, prefer audio you created or have permission to process and distribute.
The input and output paths can be changed at the bottom of
`experiments/experiment3.py`.

#### Convolution animation

```bash
python main.py
```

`main.py` visualizes:

1. The input sequence `x[k]`.
2. The shifted impulse response `h[n-k]`.
3. The pointwise product `x[k]h[n-k]`.
4. The accumulated output `y[n]`.

The script currently uses a configurable `AUDIO_REL` value near the top of the
file. Set it to an existing WAV path relative to the repository before running
the animation. The included experiment-1 audio is located at:

```text
wavs/experiment1/1.wav
```

The animation requires a Matplotlib backend capable of displaying a GUI window.

#### Function-based exercises

`experiment0.py`, `experiment1.py`, and `experiment2.py` mainly define reusable
functions rather than command-line programs. They can be imported from a Python
session or another experiment:

```python
from experiments.experiment0 import cosine
from experiments.experiment1 import convolution, n_range
from experiments.experiment2 import ir_echo
```

### Repository layout

```text
dailysignals/
├── experiments/
│   ├── experiment0.py
│   ├── experiment1.py
│   ├── experiment2.py
│   └── experiment3.py
├── matlab/
│   ├── complx_exp*.m
│   ├── unitimpulse*.m
│   ├── unitstep*.m
│   ├── systems1.m
│   └── codigo2_1.m
├── plots/
│   ├── original_*.png
│   ├── dry_*.png
│   ├── ir_*.png
│   ├── wet_*.png
│   └── y_*.png
├── wavs/
│   ├── experiment1/
│   └── experiment3/
├── main.py
└── README.md
```

### Current limitations

- Experiments use hard-coded parameters and file paths rather than a CLI.
- Python dependencies are listed manually and are not version-pinned.
- There is no automated test suite.
- Generated plots and audio outputs are stored alongside source material.
- Some early scripts are intentionally unoptimized and use direct Python loops.
- `main.py` requires its input path to be configured before use.
- The audio examples currently operate on mono signals.
- MATLAB and GNU Octave compatibility is not tested automatically.
- Naming, comments, and coding style vary between experiments as the repository
  reflects an ongoing learning process.

### Possible improvements

- Add a pinned Python dependency file.
- Add command-line arguments for input, output, duration, and effect parameters.
- Separate source audio from generated artifacts.
- Add unit tests for signal generators, convolution, and WAV conversion.
- Compare direct convolution against `numpy.convolve` and
  `scipy.signal.fftconvolve`.
- Add notebooks or short explanations connecting equations with each script.
- Standardize plot output paths and script naming.
- Expand the experiments to Fourier series, sampling, aliasing, modulation,
  filter design, and frequency response.

---

## Español

DailySignals es un repositorio personal de aprendizaje sobre señales, sistemas y
procesamiento digital de señales. Contiene pequeños experimentos escritos en
Python y MATLAB que relacionan conceptos matemáticos con gráficos,
implementaciones en tiempo discreto y procesamiento práctico de audio.

El repositorio sigue temas presentados habitualmente en *Signals and Systems* de
Oppenheim y en material de MIT OpenCourseWare. Su objetivo es practicar,
explorar y documentar el proceso de aprendizaje, no proporcionar una biblioteca
DSP preparada para producción.

> **Estado del proyecto:** espacio educativo activo. Los scripts son
> experimentos independientes y algunos parámetros y rutas se mantienen
> intencionalmente cerca del código para que resulte sencillo inspeccionarlos y
> modificarlos.

### Temas estudiados

- Señales en tiempo continuo y discreto.
- Sinusoides y exponenciales complejas.
- Escalones e impulsos unitarios.
- Desplazamientos temporales y operaciones elementales.
- Sistemas lineales e invariantes en el tiempo.
- Convolución discreta directa.
- Convolución aplicada a audio WAV.
- Respuestas al impulso, ecos y decaimiento exponencial.
- Transformadas de Fourier y espectros de magnitud.
- Filtrado básico pasa-bajos y pasa-altos.
- Procesamiento Lo-Fi mediante convolución y artefactos de cinta.
- Sistemas continuos de primer orden mediante un circuito RC.

### Implementaciones

El repositorio se divide en dos grupos complementarios de ejercicios.

#### Experimentos en Python

| Archivo | Propósito |
| --- | --- |
| `experiments/experiment0.py` | Generadores de vectores temporales, senos, cosenos, exponenciales complejas y escalones unitarios. |
| `experiments/experiment1.py` | Secuencias discretas, decaimiento exponencial e implementación indexada directa de convolución lineal. |
| `experiments/experiment2.py` | Lectura y escritura de WAV PCM, normalización de pico, respuestas al impulso artificiales y convolución directa de audio. |
| `experiments/experiment3.py` | Pipeline Lo-Fi completo con convolución FFT, filtrado, hiss, crackle, wow/flutter, mezcla dry/wet y generación de gráficos. |
| `main.py` | Animación con Matplotlib que muestra la convolución como desplazamiento, multiplicación y acumulación temporal. |

Los primeros experimentos priorizan implementaciones explícitas sobre el máximo
rendimiento. Por ejemplo, las rutinas de convolución directa permiten observar
el proceso de suma utilizado para calcular:

```text
y[n] = Σ x[k] h[n-k]
         k
```

Esto permite estudiar el algoritmo antes de sustituirlo por operaciones
optimizadas de NumPy o SciPy.

#### Ejercicios en MATLAB

El directorio `matlab/` contiene scripts breves sobre:

- Impulsos y escalones unitarios.
- Construcción de señales mediante escalones e impulsos desplazados.
- Aproximaciones continuas del impulso de Dirac.
- Exponenciales complejas y batidos.
- Análisis de frecuencia con FFT.
- Filtrado mediante promedio móvil.
- Un circuito RC de primer orden en los dominios temporal y frecuencial.

Estos scripts están pensados para abrirse, modificarse y ejecutarse
individualmente desde MATLAB. Algunos también podrían funcionar en GNU Octave,
pero actualmente no se comprueba su compatibilidad.

### Experimento destacado: convolución Lo-Fi

`experiments/experiment3.py` es el ejemplo de procesamiento de audio más
completo del repositorio. Lee un archivo, lo convierte a mono, procesa hasta los
primeros 45 segundos y escribe una versión transformada en disco.

El pipeline de procesamiento es:

```text
Audio de entrada
    │
    ├── conversión estéreo a mono
    ├── limpieza con pasa-altos
    ├── modificación tonal con pasa-bajos
    │
    ├──────────────> señal dry ───────────────────────────┐
    │                                                     │
    └── convolución FFT con una IR Lo-Fi artificial       │
            ├── hiss de banda ancha                       │
            ├── crackles cortos similares a vinilo       │
            └── modulación wow y flutter                  │
                                  │                       │
                                  └── señal wet ──────────┤
                                                          │
                                               mezcla dry/wet
                                                          │
                                            normalización de pico
                                                          │
                                                     salida WAV
```

La respuesta al impulso artificial combina:

- Un pre-delay breve.
- Una cola de ruido con decaimiento exponencial.
- Varias reflexiones tempranas.
- Filtrado pasa-bajos para obtener un tono más oscuro.
- Normalización de energía antes de la convolución.

La señal wet recibe hiss y crackle deterministas mediante generadores aleatorios
con semillas fijas. El wow y flutter se simula utilizando una posición de
lectura con retardo fraccional modulado e interpolación lineal.

### Visualizaciones generadas

El experimento Lo-Fi guarda formas de onda en el dominio temporal y espectros de
magnitud en el dominio de la frecuencia para sus etapas principales:

- Entrada original.
- Señal dry filtrada.
- Respuesta al impulso artificial.
- Señal wet convolucionada.
- Salida final mezclada.

Los PNG generados se almacenan en `plots/`. Los espectros utilizan una ventana
Hann y una FFT real, y muestran su magnitud en decibelios.

### Requisitos

#### Python

- Python 3.10 o superior.
- NumPy.
- SciPy.
- SoundFile.
- librosa.
- Matplotlib.

Se requiere Python 3.10+ porque algunos scripts utilizan sintaxis moderna de
tipos unión, como `float | None`. Los ejemplos de manipulación manual de WAV
utilizan también el módulo `wave` de la biblioteca estándar.

#### MATLAB

- MATLAB para ejecutar los ejercicios `.m`.
- Actualmente no se declaran toolboxes adicionales como requisitos.

### Configuración de Python

Clonar el repositorio y entrar en él:

```bash
git clone <repository-url>
cd dailysignals
```

Crear un entorno virtual:

```bash
python -m venv .venv
```

Activarlo en Linux o macOS:

```bash
source .venv/bin/activate
```

Activarlo en Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instalar las dependencias:

```bash
python -m pip install --upgrade pip
python -m pip install numpy scipy soundfile librosa matplotlib
```

Verificar el entorno:

```bash
python -c "import numpy, scipy, soundfile, librosa, matplotlib; print('Entorno listo')"
```

Las dependencias todavía no están fijadas a versiones concretas, por lo que no
se garantiza una reproducción exacta del entorno a lo largo del tiempo. Agregar
un `requirements.txt` o `pyproject.toml` es una mejora futura.

### Ejecución de los experimentos

Los comandos deben ejecutarse desde la raíz del repositorio para que las rutas
relativas de entrada y salida se resuelvan correctamente.

#### Pipeline de audio Lo-Fi

```bash
python experiments/experiment3.py
```

Actualmente el script lee:

```text
wavs/experiment3/jwusedto.wav
```

y escribe:

```text
wavs/experiment3/usedto_convolved.wav
```

También vuelve a generar las imágenes de `plots/`. Los archivos existentes con
los mismos nombres pueden sobrescribirse.

La entrada incluida se utiliza únicamente como fuente experimental. Al adaptar
el proyecto, es preferible usar audio propio o para el que se posea permiso de
procesamiento y distribución. Las rutas de entrada y salida pueden modificarse
al final de `experiments/experiment3.py`.

#### Animación de convolución

```bash
python main.py
```

`main.py` visualiza:

1. La secuencia de entrada `x[k]`.
2. La respuesta al impulso desplazada `h[n-k]`.
3. El producto punto a punto `x[k]h[n-k]`.
4. La salida acumulada `y[n]`.

El script utiliza actualmente un valor configurable `AUDIO_REL` cerca del
comienzo del archivo. Debe apuntar a un WAV existente relativo al repositorio
antes de ejecutar la animación. El audio incluido para el experimento 1 se
encuentra en:

```text
wavs/experiment1/1.wav
```

La animación necesita un backend de Matplotlib capaz de mostrar una ventana
gráfica.

#### Ejercicios basados en funciones

`experiment0.py`, `experiment1.py` y `experiment2.py` definen principalmente
funciones reutilizables, no programas de línea de comandos. Pueden importarse
desde una sesión de Python u otro experimento:

```python
from experiments.experiment0 import cosine
from experiments.experiment1 import convolution, n_range
from experiments.experiment2 import ir_echo
```

### Estructura del repositorio

```text
dailysignals/
├── experiments/
│   ├── experiment0.py
│   ├── experiment1.py
│   ├── experiment2.py
│   └── experiment3.py
├── matlab/
│   ├── complx_exp*.m
│   ├── unitimpulse*.m
│   ├── unitstep*.m
│   ├── systems1.m
│   └── codigo2_1.m
├── plots/
│   ├── original_*.png
│   ├── dry_*.png
│   ├── ir_*.png
│   ├── wet_*.png
│   └── y_*.png
├── wavs/
│   ├── experiment1/
│   └── experiment3/
├── main.py
└── README.md
```

### Limitaciones actuales

- Los experimentos utilizan parámetros y rutas fijas en vez de una CLI.
- Las dependencias de Python se indican manualmente y no están fijadas por
  versión.
- No existe una suite de pruebas automatizadas.
- Los gráficos y audios generados se almacenan junto con el material de entrada.
- Algunos scripts iniciales están intencionalmente sin optimizar y utilizan loops
  directos de Python.
- `main.py` necesita que su ruta de entrada sea configurada antes de utilizarlo.
- Los ejemplos de audio trabajan actualmente con señales mono.
- La compatibilidad entre MATLAB y GNU Octave no se comprueba automáticamente.
- Los nombres, comentarios y estilos varían entre experimentos porque el
  repositorio refleja un proceso de aprendizaje en desarrollo.

### Posibles mejoras

- Agregar un archivo de dependencias de Python con versiones fijadas.
- Añadir argumentos de línea de comandos para entrada, salida, duración y
  parámetros de efectos.
- Separar el audio de origen de los artefactos generados.
- Crear pruebas unitarias para generadores, convolución y conversión WAV.
- Comparar la convolución directa con `numpy.convolve` y
  `scipy.signal.fftconvolve`.
- Añadir notebooks o explicaciones breves que conecten las ecuaciones con cada
  script.
- Estandarizar las rutas de gráficos y los nombres de los scripts.
- Ampliar los experimentos hacia series de Fourier, muestreo, aliasing,
  modulación, diseño de filtros y respuesta en frecuencia.
