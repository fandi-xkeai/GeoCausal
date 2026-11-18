# GeoCausal

Implementation for **GeoCausal: Geometric Transport Weighting for Individual Treatment Effect Estimation on Networks**. This repository contains the main model, validation-based checkpoint selection, and final test evaluation. 

## Installation

Use Python 3.10 or later in a clean environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py --dataset computers --level M --exp-ids 0 --data-root ./ --device auto
```
