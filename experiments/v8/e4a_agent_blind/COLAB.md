# E4a on Colab (T4): step by step

Each block is one Colab cell. If an output is not what is described, stop and keep it.

**Start fresh:** Runtime → Disconnect and delete runtime, then Runtime → Change runtime
type → **T4 GPU**.

**Before stage 1 you need:**
- the hash of the commit that adds `SEALED_HASH.txt` (it already contains the code);
- `sealed.json` uploaded to `MyDrive/glassbox_runs/e4a/sealed.json`. Upload it in the
  Drive web page, **without opening it**. It is the file in your Mac's
  `glassbox-mech/private/e4a_sealed/` folder.

## 1. GPU

```
!nvidia-smi
```

## 2. Code at the run commit (replace RUNHASH)

```
!git clone https://github.com/designer-coderajay/glassbox-mech.git /content/glassbox-mech
%cd /content/glassbox-mech
!git checkout RUNHASH
!git log -1 --oneline
!sha256sum experiments/v8/e4a_agent_blind/questions_test.json
!cat experiments/v8/e4a_agent_blind/SEALED_HASH.txt
```

The questions hash must be
`a55b085c5ed9e7a74e081583107549cbd0f5ccda0aaa3c54855097e402a670fe`.

## 3. Environment (E1b's recipe, with the minor packages pinned this time)

```
!pip install -q uv
!uv venv /content/gbenv --python 3.11 --clear
!uv pip install --python /content/gbenv/bin/python "numpy==1.26.4" "scipy==1.17.1" "einops==0.8.2" "torch==2.10.0" "transformer-lens==2.17.0" "transformers==4.57.6" "pyarrow==23.0.0" "datasets==4.5.0" "pandas==3.0.0" "sentence-transformers==5.7.0" "bitsandbytes==0.50.2" "accelerate==1.15.0" "huggingface-hub==0.36.2" "tokenizers==0.22.2" "safetensors==0.8.0" pytest
!uv pip install --python /content/gbenv/bin/python -e . --no-deps
!/content/gbenv/bin/python -m pytest -q tests/test_v8_e4a.py tests/test_v7_checkpoint.py tests/test_v7_investigate.py
```

All tests must pass.

## 4. Drive, and the sealed file's hash (it must match step 2's SEALED_HASH.txt)

```
from google.colab import drive
drive.mount("/content/drive")
```

```
!/content/gbenv/bin/python -I experiments/v8/e4a_agent_blind/menu.py /content/drive/MyDrive/glassbox_runs/e4a/sealed.json
```

It prints `OK <hash>`. Check by eye that the hash equals the one in `SEALED_HASH.txt`.
The command prints nothing else about the file.

## 5. Stage 1 (repeat this exact cell after a disconnect)

```
!cd /content/glassbox-mech && /content/gbenv/bin/python experiments/v8/e4a_agent_blind/run.py --stage main --backend hf --sealed /content/drive/MyDrive/glassbox_runs/e4a/sealed.json --out /content/drive/MyDrive/glassbox_runs/e4a/attempt1 2>&1 | tee -a /content/drive/MyDrive/glassbox_runs/e4a/stage1_log.txt
```

- It shows one line per question: `main I1 question n/24 …`, then I2 and I3.
- It ends with `stage 1 done; gate passed: True` (or False, which is a result, not
  an error).
- After a disconnect, run steps 1–4 again and then this same cell. Finished questions
  load from Drive. Tell me, so the resume is disclosed.

## 6. Download stage 1 only

```
!cd /content/drive/MyDrive/glassbox_runs/e4a && zip -r /content/e4a_stage1.zip attempt1/stage1.json attempt1/pip_freeze_main.txt attempt1/checkpoint_main stage1_log.txt
from google.colab import files
files.download("/content/e4a_stage1.zip")
```

Upload `e4a_stage1.zip` in the chat. **Do not upload or zip `sealed.json`.**
Stage 2 cells come after `DIAGNOSIS.md` is committed.
