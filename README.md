# SkinTel

A multimodal AI-powered dermatological risk-screening system, built as a
research/hackathon project under Team Mantrana Healthcare's inSAIghts
initiative. SkinTel combines skin lesion images, patient-reported symptoms,
and blood marker data to screen for dermatological conditions — designed
around real smartphone photo capture, not dermoscopic imaging, with a focus
on usability for rural/underserved populations in India.

**This is a clinical decision-support research tool, not a diagnostic
device.** SkinTel is designed to function as an assistive layer for
registered medical practitioners, consistent with India's Telemedicine
Practice Guidelines (2020), which do not permit AI systems to independently
diagnose or prescribe.

## Architecture

Six-module pipeline:

1. **Data Bedrock** — training data lakehouse (Parquet + MinIO), MongoDB
   clinical knowledge base, patient submission storage
2. **Gateway** — dual-stream (close-up + wide-angle) image preprocessing:
   quality gating, hair removal, color normalization, SAM-based lesion
   segmentation, shape feature extraction (ABCDE criteria)
3. **Visual Intelligence** — Swin Transformer (Swin-T) image classifier
4. **Clinical Context** — rule-based symptom confirmation and conditional
   blood-marker gating
5. **Multimodal Fusion** — combines image, symptom, and blood signals into
   a final risk assessment *(in development)*
6. **Standards & UI** — explainability (Grad-CAM), FHIR/ICD-11 output,
   patient and clinician interfaces *(in development)*

## Current Status

| Module | Status |
|---|---|
| 1 — Data Bedrock | Complete |
| 2 — Gateway | Complete |
| 3 — Visual Intelligence | Baseline trained |
| 4 — Clinical Context | Rule engine built |
| 5 — Multimodal Fusion | Not started |
| 6 — Standards & UI | Not started |

**Module 3 baseline:** Swin-T fine-tuned on a real, file-verified subset of
4 public dermatology datasets (Fitzpatrick17k, PAD-UFES-20, SCIN,
DermaCon-IN), 102 effective classes, 14,448 images — 43.5% test accuracy,
44.78% macro-F1. A focused retraining effort on 15 well-differentiated
diseases (5 look-alike pairs + 5 visually distinct conditions), sourced
entirely from DermaCon-IN's real Indian clinical images, is in progress to
improve on this baseline — see `references/skintel_15_disease_dataset_plan.txt`.

## Tech Stack

- **Backend:** FastAPI, Celery, Redis
- **ML:** PyTorch, Swin Transformer (`timm`), Segment Anything Model (SAM)
- **Data:** MongoDB (clinical knowledge base + patient records), MinIO
  (object storage), Apache Parquet / PyArrow (training lakehouse)
- **Infra:** Docker, Docker Compose, NVIDIA Container Toolkit (GPU passthrough)

## Datasets

**Current focus:** [DermaCon-IN](https://arxiv.org/abs/2508.03619) — a
NeurIPS 2025 dataset of 5,450 real clinical images from South Indian
outpatient clinics, 245 disease labels. All active training now uses a
focused 15-disease subset of this dataset (5 look-alike pairs + 5 visually
distinct conditions) — see
`references/skintel_15_disease_dataset_plan.txt`.

**Original baseline (102-class, 4-dataset):** the initial Module 3 baseline
(43.5% accuracy / 44.78% macro-F1) was trained across
[Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k),
[PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1),
[SCIN](https://github.com/google-research-datasets/scin), and DermaCon-IN
combined. That combined set was heavily class-imbalanced (128 collapsed
labels, many near the minimum-sample threshold), which capped achievable
accuracy regardless of architecture choices. The switch to a focused,
single-source, class-balanced 15-disease set is a deliberate experiment to
isolate and demonstrate that the underlying model architecture performs
substantially better once the class-imbalance problem is removed — not an
abandonment of the original data.

## Setup

### Prerequisites
- NVIDIA GPU + driver (CUDA 12.1-compatible)
- Docker + Docker Compose + NVIDIA Container Toolkit
- Python 3.11 (via [pyenv](https://github.com/pyenv/pyenv) recommended, since
  `torch==2.5.1+cu121` does not ship GPU wheels for newer Python versions)

### Local backend

```bash
git clone https://github.com/sashankcheru/Skintel.git
cd Skintel

# Python environment (training/inference dependencies)
pyenv install 3.11.9
~/.pyenv/versions/3.11.9/bin/python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt

# Environment variables
cp .env.example .env   # fill in your own values

# Full service stack
./docker-setup.sh      # interactive menu — choose "Start all services"
```

Verify:
```bash
curl http://localhost:8000/health
```

### Training on Kaggle

Model training (Module 3) is designed to run on Kaggle's free GPU tier
rather than locally, given typical local hardware/network constraints:

```python
!git clone https://github.com/sashankcheru/Skintel.git
%cd Skintel
!pip install -r requirements-kaggle.txt -q
```

`requirements-kaggle.txt` installs only the packages Kaggle's environment
doesn't already provide (Kaggle ships PyTorch + CUDA pre-installed and
GPU-matched — do not install `torch` from `requirements.txt` on Kaggle).

## Project Structure

```
modules/
  module1_bedrock/     # Data lakehouse, MongoDB clients, ETL, seeding
  module2_gateway/      # Image preprocessing: quality gate, hair removal,
                         # segmentation (SAM), color normalization
  module3_vision/       # Swin-T dataset, model, training, evaluation
  module4_context/      # Symptom + blood marker rule engine
  module5_brain/         # Multimodal fusion (in development)
  module6_standards/     # Explainability, FHIR output, UI (in development)
references/             # Roadmap, dataset planning documents
```

## Regulatory & Privacy Considerations

Any production deployment of SkinTel in India must account for:
- **DPDPA 2023** — health data is sensitive personal data requiring
  explicit consent, data minimization, and a documented right-to-erasure
  mechanism
- **CDSCO Medical Device Software (SaMD) guidance** — AI-based diagnostic
  software, particularly for malignant lesion screening, is subject to
  risk-based classification (up to Class C) under the Medical Devices
  Rules, 2017
- **Telemedicine Practice Guidelines, 2020** — AI may only function as
  clinical decision support under a registered medical practitioner's
  supervision, never as an independent diagnostic authority

See `references/SkinTel_Roadmap_Updated.txt` for the full compliance
discussion and production architecture plan.

## License

Apache-2.0 — see `LICENSE`.

## Acknowledgements

Developed under Team Mantrana Healthcare's inSAIghts research initiative,
Sri Sathya Sai Institute of Higher Learning.
