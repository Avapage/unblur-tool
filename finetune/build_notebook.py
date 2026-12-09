#!/usr/bin/env python3
"""Build Unblur_Restormer_Finetune.ipynb with the training and
export scripts embedded verbatim, so the notebook is the single
self-contained artifact the user uploads to Colab."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
train_src = open(os.path.join(HERE, 'finetune_restormer.py')).read()
export_src = open(os.path.join(HERE, 'export_onnx.py')).read()


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(True)}


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {},
            'outputs': [], 'source': text.splitlines(True)}


cells = [
    md("# Unblur Tool: Restormer fine-tune on heavy defocus\n"
       "\n"
       "Fine-tunes the published DPDD Restormer defocus model on heavy\n"
       "defocus (real DPDD pairs plus synthetic disk blur at radius\n"
       "4 to 24, spatially varying variants, JPEG recompression), then\n"
       "exports the result to ONNX for the Android app.\n"
       "\n"
       "**How to run:** Runtime menu, Change runtime type, GPU (T4).\n"
       "Then Runtime, Run all. Everything persistent (data, weights,\n"
       "checkpoints, exports) lives in your Google Drive under\n"
       "`unblur-finetune/`, so when Colab disconnects you just open\n"
       "the notebook again and Run all: training resumes from the\n"
       "last checkpoint automatically.\n"
       "\n"
       "The first session spends a while downloading (pretrained\n"
       "weights, the DPDD dataset, about 4 GB total). Later sessions\n"
       "skip straight to training."),
    code("!nvidia-smi"),
    code("from google.colab import drive\n"
         "drive.mount('/content/drive')\n"
         "import os\n"
         "WORK = '/content/drive/MyDrive/unblur-finetune'\n"
         "for d in ['pretrained', 'dpdd', 'ckpt', 'export']:\n"
         "    os.makedirs(os.path.join(WORK, d), exist_ok=True)\n"
         "print('WORK =', WORK)"),
    code("!git clone --depth 1 https://github.com/swz30/Restormer.git /content/Restormer\n"
         "!pip -q install gdown onnx onnxconverter-common\n"
         "print('repo and tools ready')"),
    code("%%writefile /content/finetune_restormer.py\n" + train_src),
    code("%%writefile /content/export_onnx.py\n" + export_src),
    code("import glob, os\n"
         "# The Restormer repo's Google Drive folder for the weights\n"
         "# is dead (404 since some time before Dec 2026); the same\n"
         "# published checkpoint is mirrored on Hugging Face.\n"
         "from huggingface_hub import list_repo_files, hf_hub_download\n"
         "dest = os.path.join(WORK, 'pretrained')\n"
         "if not glob.glob(os.path.join(dest, '**', '*.pth'), recursive=True):\n"
         "    files = list_repo_files('deepinv/Restormer')\n"
         "    cand = [f for f in files if 'single' in f.lower() and f.endswith('.pth')]\n"
         "    print('candidates:', cand)\n"
         "    hf_hub_download('deepinv/Restormer', cand[0], local_dir=dest)\n"
         "pths = glob.glob(os.path.join(dest, '**', '*.pth'), recursive=True)\n"
         "print('\\n'.join(pths))\n"
         "single = [p for p in pths if 'single' in os.path.basename(p).lower()]\n"
         "WEIGHTS = single[0] if single else pths[0]\n"
         "print('initial weights:', WEIGHTS)"),
    code("import glob, os\n"
         "# The DPDD Google Drive zip is dead too (404); the train\n"
         "# split is mirrored on Hugging Face as PNG pairs.\n"
         "from huggingface_hub import snapshot_download\n"
         "dpdd_root = os.path.join(WORK, 'dpdd')\n"
         "found = glob.glob(os.path.join(dpdd_root, '**', 'inputC'), recursive=True)\n"
         "if not found:\n"
         "    try:\n"
         "        snapshot_download('YUANxy2026/DPDD', repo_type='dataset',\n"
         "                          local_dir=dpdd_root,\n"
         "                          allow_patterns=['dd_dp_dataset_png/train_c/**'])\n"
         "    except Exception as e:\n"
         "        print('dataset download failed, trying as model repo:', e)\n"
         "        snapshot_download('YUANxy2026/DPDD',\n"
         "                          local_dir=dpdd_root,\n"
         "                          allow_patterns=['dd_dp_dataset_png/train_c/**'])\n"
         "    found = glob.glob(os.path.join(dpdd_root, '**', 'inputC'), recursive=True)\n"
         "DPDD_TRAIN = os.path.dirname(found[0])\n"
         "print('DPDD train dir:', DPDD_TRAIN)\n"
         "print('pairs:', len(glob.glob(os.path.join(DPDD_TRAIN, 'inputC', '*'))))"),
    md("## Train\n"
       "\n"
       "Runs up to 60,000 iterations total across sessions. This cell\n"
       "trains until the Colab session ends; checkpoints are saved to\n"
       "Drive every 1,000 iterations and the best validation model as\n"
       "`best.pth`. If the cell errors with CUDA out of memory, change\n"
       "`--batch 4` to `--batch 2` and run it again."),
    code("import os\n"
         "cmd = (\n"
         "    'python /content/finetune_restormer.py '\n"
         "    '--restormer-repo /content/Restormer '\n"
         "    f'--dpdd-train \"{DPDD_TRAIN}\" '\n"
         "    f'--weights \"{WEIGHTS}\" '\n"
         "    f'--out-dir \"{WORK}/ckpt\" '\n"
         "    '--iters 60000 --patch 256 --batch 4 --lr 1e-4 --resume'\n"
         ")\n"
         "print(cmd)\n"
         "os.system(cmd)"),
    md("## Export\n"
       "\n"
       "Exports the best checkpoint (or the latest one) to ONNX FP32\n"
       "and FP16 in `unblur-finetune/export/` on your Drive."),
    code("import os\n"
         "src = os.path.join(WORK, 'ckpt', 'best.pth')\n"
         "if not os.path.exists(src):\n"
         "    src = os.path.join(WORK, 'ckpt', 'last.pth')\n"
         "print('exporting', src)\n"
         "cmd = (\n"
         "    'python /content/export_onnx.py '\n"
         "    '--restormer-repo /content/Restormer '\n"
         "    f'--weights \"{src}\" '\n"
         "    f'--out-dir \"{WORK}/export\"'\n"
         ")\n"
         "print(cmd)\n"
         "os.system(cmd)"),
    md("## Done, hand it back\n"
       "\n"
       "Download `restormer_finetuned_fp16.onnx` from Drive\n"
       "(`unblur-finetune/export/`) and send it to Muse. It gets\n"
       "measured on the standard protocol (disk radius 6, 14, 20)\n"
       "against the current model: it ships in the app only if it\n"
       "beats the current Restormer at radius 14 and 20."),
]

nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                   'language_info': {'name': 'python'},
                   'accelerator': 'GPU'},
      'nbformat': 4, 'nbformat_minor': 0}

out = os.path.join(HERE, 'Unblur_Restormer_Finetune.ipynb')
with open(out, 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote', out, os.path.getsize(out), 'bytes')
