# kie-layout-consensus

Key information extraction from forms with LayoutLMv3, trained and tested under several layout
inputs. Work in progress: no results yet.

## Run

```bash
pip install -r requirements.txt      # the CUDA build must support your GPU (Blackwell: 12.8 or later)
python -m pytest -q tests            # no download needed
scripts/get_data.sh                  # EC-FUNSD
SEEDS=0 scripts/run_ablation.sh runs/smoke --limit 4 --steps 5 --batch 2
scripts/run_ablation.sh runs/dev --holdout 30     # tune here: pages held out of the training set
RUNS=cv scripts/run_ablation.sh runs/cv           # or 5-fold inside the training set, four main runs
RUNS=robust scripts/run_ablation.sh runs/robust   # 5-fold, one test per kind of box error
scripts/run_ablation.sh runs/test                 # then once on the test set
python scripts/summarize.py runs/test
```

`RUNS=boundary scripts/run_ablation.sh ...` runs the training-only re-cut views and their label-free control.

The first run downloads `microsoft/layoutlmv3-base` from Hugging Face.

### On Kaggle

[Open `notebooks/kaggle_dev.ipynb` in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/Ngahoang2005/kie-layout-consensus/blob/main/notebooks/kaggle_dev.ipynb),
check that a GPU and Internet are on, then choose Save Version, Save & Run All.

Do not install `requirements.txt` there, because it could replace Kaggle's own PyTorch. `--batch 2 --accum 4`
keeps the effective batch at 8 with less memory. Results stay in the output of the saved version.
Mixed precision falls back to float16 on GPUs without bfloat16.

## Scores

Exact-match entity F1. `cross_segment_recall` is the recall on entities that span more than one annotated
segment. The last checkpoint is always the one tested, never the best one on the test set. Every layout input
keeps the word order of the dataset, which follows the annotated segments.

## Credits

- Data: [EC-FUNSD](https://github.com/chongzhangFDU/ROOR-Datasets) (CC BY 4.0), built on FUNSD. Not included here.
- The entity decoding rule and the noisy-layout setting follow Zhang et al., Findings of EACL 2026
  ([paper](https://aclanthology.org/2026.findings-eacl.1/), [code](https://github.com/chongzhangFDU/ROOR)), re-implemented.
- CORD v2 (CC BY 4.0, Park et al., 2019) is converted by `scripts/make_cord.py`. Not included here.
- Backbone: LayoutLMv3 (Huang et al., 2022); its weights have their own licence.

`ocr/tesseract_lines.json` holds, for every EC-FUNSD word, the box of the text line that Tesseract 5.3.4 found on the page image (`scripts/make_ocr_boxes.py`); `ocr/paddle_lines.json` holds the same for the PP-OCR text detector (rapidocr-onnxruntime 1.2.3) and `ocr/easyocr_lines.json` for EasyOCR 1.7.2. They are derived from EC-FUNSD (CC BY 4.0).
