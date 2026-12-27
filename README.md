# LPCV-1: LPCVC 2027 Track 1 practice

Learning exercises for the IEEE Low-Power Computer Vision Challenge 2027, Track 1 (Object Retrieval).

## Folder layout

```
LPCV-1/
  ex1_simple.ipynb            Exercise 1 notebook (start here)
  data/
    ex1_data/                 test set: 100 ILIAS objects
    ex1_data_small/           test set: 5 objects, for quick checks
  tools/
    prepare_ilias_testset.py  builds the test sets from ILIAS (Hugging Face)
  archive/                    earlier script version of Exercise 1 (not needed)
  requirements.txt
```

## Setup (once)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
qai-hub configure --api_token YOUR_TOKEN
```

## Exercise 1: CLIP on Arduino VENTUNO Q, FP32 vs INT8

1. Open `ex1_simple.ipynb` in VS Code and select the `.venv` kernel.
2. The notebook selects `Arduino VENTUNO Q` from your Qualcomm AI Hub device list.
3. Run the cells in order with Shift+Enter.

Steps 1-4 run on the laptop. Steps 5-8 use Arduino VENTUNO Q through Qualcomm AI Hub. Step 9 prints the comparison.

## Rebuilding the test set

Run from this folder:

```bash
python tools/prepare_ilias_testset.py --inspect_only
python tools/prepare_ilias_testset.py --overwrite
```
