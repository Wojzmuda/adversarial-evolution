# YOLOv8 Robustness Analysis – Genetic Programming Project

**Authors:** Wojciech Żmuda, Kamil Zdański  
**Group:** 2

[Polska wersja](#wersja-polska) | [English version](#english-version)

---

## Wersja polska

### 1. Opis projektu

Projekt realizowany w ramach zajęć z programowania genetycznego. Jego celem jest badanie odporności modeli detekcji obiektów na modyfikacje obrazu w określonym obszarze zainteresowania (ROI).

Projekt wykorzystuje modele YOLOv8 oraz YOLOv8-pose, bibliotekę OpenCV i programowanie genetyczne (GP).

### 2. Struktura projektu

```text
project/
├── data/
│   ├── raw/
│   ├── prepared/
│   ├── debug/
│   └── roi_data.json
├── prepare_data.py
├── evaluator.py
├── .gitignore
└── README.md
```

| Plik / katalog | Opis |
|---|---|
| `data/raw/` | Zdjęcia źródłowe |
| `data/prepared/` | Przygotowane zdjęcia |
| `data/debug/` | Obrazy diagnostyczne |
| `data/roi_data.json` | Metadane i wyniki pomiarów |
| `prepare_data.py` | Przygotowanie danych i wyznaczanie ROI |
| `evaluator.py` | Funkcje pomiarowe i baseline |

### 3. Wymagania

- Python
- NumPy
- OpenCV
- Ultralytics
- PyTorch
- Karta graficzna NVIDIA z obsługą CUDA

### 4. Instalacja zależności

Zalecane jest utworzenie osobnego środowiska wirtualnego:

```bash
python -m venv .venv
```

Aktywacja środowiska w Windows:

```powershell
.venv\Scripts\activate
```

Aktywacja środowiska w Linux:

```bash
source .venv/bin/activate
```

Podstawowe zależności:

```bash
pip install ultralytics opencv-python numpy
```

PyTorch należy zainstalować w wersji zgodnej z posiadaną kartą graficzną i środowiskiem CUDA.

### 5. Dane wejściowe

Zdjęcia źródłowe przechowywane są w katalogu `data/raw/` w formacie JPG.

Eksperyment zakłada wykorzystanie zdjęć przedstawiających pojedyncze osoby. Przygotowanie danych obejmuje kontrolę rozdzielczości, odczyt obrazu oraz zapis metadanych.

### 6. Opis modułów

#### prepare_data.py

Moduł odpowiedzialny za:

- Wczytywanie i skalowanie zdjęć.
- Selekcję danych.
- Detekcję obiektów.
- Analizę punktów szkieletowych.
- Zapis współrzędnych ROI.
- Generowanie obrazów diagnostycznych.

#### evaluator.py

| Funkcja | Opis |
|---|---|
| `compute_iou()` | Obliczanie współczynnika Intersection over Union |
| `apply_patch()` | Modyfikacja kopii obrazu w zadanym obszarze |
| `evaluate_patch()` | Pomiar dla pojedynczego obrazu |
| `evaluate_batch()` | Przetwarzanie obrazów paczkami |

### 7. Format wyników

Metadane zapisywane są w pliku `data/roi_data.json`.

Poszczególne rekordy zawierają:

- `base_conf` – bazową pewność detekcji.
- `person_box` – współrzędne ramki osoby.
- `roi_box` – współrzędne obszaru zainteresowania.
- `fallback_used` – informację o wykorzystaniu mechanizmu awaryjnego.
- `black_conf` – wynik pomiaru dla czarnego prostokąta.

### 8. Aktualny stan projektu

- [x] Przygotowanie zdjęć
- [x] Wyznaczanie ROI
- [x] Implementacja ewaluatora
- [x] Implementacja podstawowego baseline'u
- [ ] Pełna weryfikacja poprawności pomiarów
- [ ] Programowanie genetyczne
- [ ] Porównanie z przeszukiwaniem losowym
- [ ] Wykresy i analiza wyników
- [ ] Porównanie różnych modeli

### 9. Ograniczenia

Aktualna implementacja zakłada dostępność GPU z obsługą CUDA oraz zdjęcia przedstawiające pojedyncze osoby.

Brak zwróconej detekcji nie oznacza rzeczywistej zerowej pewności modelu. Wyniki należy interpretować z uwzględnieniem konfiguracji detektora.

Projekt ma charakter akademicki i jest przeznaczony do kontrolowanego badania odporności modeli, a nie do obchodzenia rzeczywistych systemów bezpieczeństwa.

---

## English version

### 1. Project overview

This project was developed as part of a Genetic Programming course. Its objective is to investigate the robustness of object detection models against image modifications within a specified region of interest (ROI).

The project uses YOLOv8, YOLOv8-pose, OpenCV, and Genetic Programming (GP).

### 2. Project structure

```text
project/
├── data/
│   ├── raw/
│   ├── prepared/
│   ├── debug/
│   └── roi_data.json
├── prepare_data.py
├── evaluator.py
├── .gitignore
└── README.md
```

| File / directory | Description |
|---|---|
| `data/raw/` | Original input images |
| `data/prepared/` | Preprocessed images |
| `data/debug/` | Diagnostic images |
| `data/roi_data.json` | Metadata and measurement results |
| `prepare_data.py` | Data preprocessing and ROI extraction |
| `evaluator.py` | Measurement functions and baseline |

### 3. Requirements

- Python
- NumPy
- OpenCV
- Ultralytics
- PyTorch
- CUDA-compatible NVIDIA GPU

### 4. Installation

Creating a separate virtual environment is recommended:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

Activate the environment on Linux:

```bash
source .venv/bin/activate
```

Install the basic dependencies:

```bash
pip install ultralytics opencv-python numpy
```

Install a version of PyTorch compatible with your GPU and CUDA environment.

### 5. Input data

Original JPG images are stored in the `data/raw/` directory.

The experiment assumes that each image contains a single person. Data preparation includes resolution validation, image loading, and metadata storage.

### 6. Module overview

#### prepare_data.py

This module is responsible for:

- Image loading and resizing.
- Data selection.
- Object detection.
- Pose keypoint analysis.
- ROI coordinate storage.
- Diagnostic image generation.

#### evaluator.py

| Function | Description |
|---|---|
| `compute_iou()` | Calculates Intersection over Union |
| `apply_patch()` | Modifies a copy of an image within a specified region |
| `evaluate_patch()` | Performs a single-image measurement |
| `evaluate_batch()` | Processes images in batches |

### 7. Output format

Metadata is stored in `data/roi_data.json`.

Each record contains:

- `base_conf` – original detection confidence.
- `person_box` – person bounding box coordinates.
- `roi_box` – region of interest coordinates.
- `fallback_used` – indicates whether the fallback mechanism was used.
- `black_conf` – measurement result for the black rectangle baseline.

### 8. Project status

- [x] Image preprocessing
- [x] ROI extraction
- [x] Evaluator implementation
- [x] Basic baseline implementation
- [ ] Full measurement validation
- [ ] Genetic Programming
- [ ] Random search comparison
- [ ] Result visualization and analysis
- [ ] Cross-model comparison

### 9. Limitations

The current implementation assumes a CUDA-compatible GPU and images containing a single person.

The absence of a returned detection does not necessarily indicate zero model confidence. Results must be interpreted according to the detector configuration.

This project is intended for academic research and controlled model robustness evaluation, not for bypassing real-world security systems.
