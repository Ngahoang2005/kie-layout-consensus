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
scripts/run_ablation.sh runs/test                 # then once on the test set
python scripts/summarize.py runs/test
```

The first run downloads `microsoft/layoutlmv3-base` from Hugging Face.

### On Kaggle

Turn on a GPU and Internet in the notebook settings, then:

```python
!git clone https://github.com/Ngahoang2005/kie-layout-consensus.git
%cd kie-layout-consensus
!scripts/get_data.sh
!SEEDS="0" scripts/run_ablation.sh /kaggle/working/dev --holdout 30 --batch 2 --accum 4
```

Do not install `requirements.txt` there, because it could replace Kaggle's own PyTorch. `--batch 2 --accum 4`
keeps the effective batch at 8 with less memory. Finished runs are skipped, so one seed per session works.
Mixed precision falls back to float16 on GPUs without bfloat16.

## Scores

Exact-match entity F1. `cross_segment_recall` is the recall on entities that span more than one annotated
segment. The last checkpoint is always the one tested, never the best one on the test set. Every layout input
keeps the word order of the dataset, which follows the annotated segments.

## Credits

- Data: [EC-FUNSD](https://github.com/chongzhangFDU/ROOR-Datasets) (CC BY 4.0), built on FUNSD. Not included here.
- The entity decoding rule and the noisy-layout setting follow Zhang et al., Findings of EACL 2026
  ([paper](https://aclanthology.org/2026.findings-eacl.1/), [code](https://github.com/chongzhangFDU/ROOR)), re-implemented.
- Backbone: LayoutLMv3 (Huang et al., 2022); its weights have their own licence.
