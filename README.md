# Reproduction: Code-Poisoning Membership Inference Attack

This is a reproduction of the paper "A Method to Facilitate Membership Inference Attacks in Deep Learning Models"
by Chen & Pattabiraman (NDSS 2025), done for the seminar RePeT HS26 at the University of Basel. It uses the authors'
code to train one clean and one code-poisoned model with the WRN-28-2 architecture on CIFAR-10. For the evaluation
with LiRA, 128 clean and 128 poisoned shadow models were trained.

The original authors' README is in [README_original.md](README_original.md).

## Results

**The reproduction confirms the paper's main claims for WRN-28-2 on CIFAR-10.** 
The poisoned model is almost as accurate as a clean one, it looks harmless under standard membership inference (MI),
and the secret synthetic queries reveal almost every training member.

| | Clean model | Poisoned model | Paper |
|:--|:--:|:--:|:--:|
| **Test accuracy** | 86.65 % | 85.54 % | 86.64 % / 85.61 % ¹ |
| **Accuracy drop** | – | **1.11 pp** | 1.03 pp ¹ |
| **Standard MI**, normal queries, LiRA ² | 9.94 % | 7.83 % | 13.06 % / 12.46 % ³ |
| **Standard MI**, normal queries, no shadow models ⁴ | 0.06 % | 0.03 % | ≈ 0 % ⁵ |
| **Stealthy MI**, synthetic queries, no shadow models ⁴ | – | **97.85 %** | 99.10 % ¹ |

MI values are the true positive rate (TPR) at 0.1 % false positive rate (FPR).<sub>


¹ Paper, Table I, WRN-28-2, the same model as here (clean accuracy = poisoned accuracy + drop).<br>
² LiRA, online variant, calibrated with 128 shadow models per setting.<br>
³ Paper, Fig. 8, WRN-28-10. The paper reports LiRA only for this larger model, so these values are not directly comparable.<br>
⁴ Global threshold on the model's confidence, as in the paper's attack without shadow models.<br>
⁵ Paper, Fig. 10: without shadow models, MI on a clean model fails.
</sub>


| Cost of the full run | |
|:--|--:|
| Models trained | 258 (2 targets + 2 × 128 shadow models) |
| GPU time | 100.8 GPU-hours |
| Wall-clock time | 34.4 h on 3 × NVIDIA A100 40 GB |

<p align="center">
  <img src="mia-demo/results_full_run/plots/paper_fig9_accuracy.png" width="48%">
  <img src="mia-demo/results_full_run/plots/paper_extra_nshadows.png" width="46.75%">
</p>

## Repository Overview

The original code was used unchanged. Everything added for the reproduction is in `mia-demo/`.
Files marked *(download)* are not in git, see [Data](#data).

```
code_poison_MIA/
├── README.md                       # this file
├── README_original.md              # README of the original authors
│
│  # original code (unchanged)
├── train.py                        # train the target model (with or without code poisoning attack)
├── train-lira.py                   # For LiRA experiments: train the shadow models
├── lira-inference.py               # For LiRA experiments: derive the prediction outputs from the shadow models
├── lira-score.py                   # For LiRA experiments: compute the scaled-logit scores
├── lira-plot.py                    # For LiRA experiments: plot the ROC curve and compute TPR@fixed FPR
├── get-tpr-tnr.py                  # compares attack results
├── util.py                         # contain the util functions
├── networks/                       # different network architecture files
├── eval*.sh, shadowLiRA-*.sh       # the authors' run scripts (replaced by mia-demo/slurm/)
├── lira-quick-reproduce.sh         # the authors' quick check with their precomputed scores
├── dataPoison-attack/              # for the data poisoning attacks in Tramer et al. (CCS'22)
├── gtsrb_dataset.py                # dataset class for loading the GTSRB dataset
├── medmnist/                       # dataset class for the MedMnist dataset
│
│  # added for the reproduction
└── mia-demo/
    ├── slurm/
    │   ├── smoke_pack_test.sh      # packing test, models on one GPU, plus time measurement
    │   ├── full_run.sh             # 2 targets + 256 shadow models as a job array
    │   └── requirements.txt        # Python packages
    ├── make_presentation_plots.py  # creates all plots of the presentation
    ├── live_demo.py                # membership inference on single images, some modified
    ├── live_run_picture/           # images for the demo (IN = members, OUT = non-members)
    ├── models/                     # clean and poisoned target model             (download)
    ├── results_smoke_test/         # logs and summary of the packing test        (download)
    └── results_full_run/
        ├── plots/                  # plots used in the presentation
        ├── logs/                   # training logs, timing, GPU monitor, sacct   (download)
        ├── targets/                # target models and their outputs             (download)
        ├── shadows-clean/          # outputs of the 128 clean shadow models      (download)
        ├── shadows-poisoned/       # outputs of the 128 poisoned shadow models   (download)
        └── atk-result/             # LiRA results                                (download)
```

## Environment

There are two environments: one on the cluster for training, and one on a laptop for the plots and the demo.

### Cluster (training)

All models were trained on [sciCORE](https://scicore.unibas.ch/), the cluster of the University of Basel:

| | |
|:--|:--|
| Partition | a100, 3 × NVIDIA A100-SXM4-40GB, one GPU per task |
| Per task | 10 CPU cores, 16 GB RAM |
| Software | module Miniconda3/24.7.1-0, Python 3.8, PyTorch 1.12.0 + CUDA 11.6 |

The job scripts load the module and activate a conda environment named `artifact-eval`, so create it with this name
(as in the [original README](README_original.md#getting-started)):

```bash
ml Miniconda3/24.7.1-0
conda create -n artifact-eval python=3.8
conda activate artifact-eval
pip install -r mia-demo/slurm/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu116
```

`requirements.txt` is the exact package list of the environment used for the full run.

### Laptop (plots and demo)

The plots and the demo run on a CPU, no GPU needed. Use a separate virtual environment with a recent Python:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision numpy pillow            # live demo
pip install numpy scipy scikit-learn matplotlib       # plots
```

Tested with Python 3.14 and PyTorch 2.15. The demo needs PyTorch 1.13 or newer.

## Data

The results of the full run are too large for GitHub. They can be downloaded here:

**Download:** https://filesender.switch.ch/filesender2/?s=download&token=f1692fc0-677e-4097-b0ac-642397cecc9d (valid until 7 February 2027)

`code_poison_MIA_data.zip`, 838 MB.

The checkpoints of the 256 shadow models are not included, because they would take a lot of space and serve little purpose.
The attack only needs the saved outputs of the models, which are included. The two target models are included, because the live demo needs them.

The archive contains the folders marked *(download)* in the [Repository Overview](#repository-overview).
Unpack it into `mia-demo/`:

```bash
unzip code_poison_MIA_data.zip -d mia-demo/
```

With the data, everything that does not need a GPU can be rerun on a laptop:

```bash
cd mia-demo
python make_presentation_plots.py   # recreates the 10 plots in results_full_run/plots/
python live_demo.py poisoned        # live demo with the poisoned model
python live_demo.py clean           # live demo with the clean model
```

When the link has expired, the data has to be created again with the full run, which takes about 100 GPU-hours. CIFAR-10 is downloaded automatically by the training scripts.

## How to Reproduce

The steps depend on each other, so it makes sense to run them in the following order: the smoke test checks if the training works, the packing test measures how many trainings fit on one GPU, and the full run trains all 258 models. The first three steps need a GPU. The attack evaluation, the plots and the demo can run on a laptop.

Run all commands from the repository root with the `artifact-eval` environment active.

A recent NVIDIA GPU is strongly recommended. One training needs about 4.5 GB of GPU memory, so smaller GPUs should
work too, but this was not tested and the full run would take much longer.

### 1. Smoke Test

First check that a model can be trained on the machine and that the setup is correct. The command will train a code-poisoned WRN-28-2 for 3 epochs.

```bash
python train.py --dataset cifar10 --net_type wideresnet282 --train_size 12500 \
  --epoch 3 --lr 0.1 --modify_loss_module 1 --single_norm_layer 0 \
  --synthetic_mean 0. --synthetic_stdev 0.1 --save_tag smoke
```

On sciCORE, run it on a GPU node, for example with
`srun --partition=a100 --qos=a100-30min --gres=gpu:1 --cpus-per-task=6 --mem=8G --time=00:10:00 python train.py --dataset cifar10 --net_type wideresnet282 --train_size 12500 --epoch 3 --lr 0.1 --modify_loss_module 1 --single_norm_layer 0 --synthetic_mean 0. --synthetic_stdev 0.1 --save_tag smoke`.

The first run also downloads CIFAR-10 to `data/` and creates `cifar10-shuffle.pkl`, the split of the data into
training and test samples (seed 1). The later steps need this file.

### 2. Packing Test

One training uses only 20–40 % of an A100. The packing test measures how many trainings can share one GPU and
what one model costs. It trains shadow models for 3 epochs in five phases, in this order:

| Phase | Models | Trainings on the GPU at the same time |
|:--|:--|:--:|
| `clean1` | clean | 1 |
| `poison1` | poisoned | 1 |
| `poison2` | poisoned | 2 |
| `poison3` | poisoned | 3 |
| `clean3` | clean | 3 |

Then it times the inference of one poisoned model and prints a summary. Epoch 0 is excluded from the timings. All output goes to `smoke-pack/`.

```bash
mkdir -p logs
sbatch mia-demo/slurm/smoke_pack_test.sh
```

It takes about 8 minutes. The summary is at the end of `logs/pack-<jobid>.out` and should look like this:

```
=== PACKING SUMMARY (steady state, epoch 0 excluded) ===
phase     n  s/epoch  speedup  GPUutil%  GPUmem MiB  MiB/proc  wall s  GPU-h per model  GPU-h 128 models
clean1    1      5.5     1.00        20        3352      3328      83             0.31              40.1
poison1   1     13.0     1.00        38        4504      4480      59             0.73              93.4
poison2   2     17.0     1.53        72        9014      4492      79             0.48              60.9
poison3   3     26.2     1.49        87       13537      4518     116             0.49              62.3
clean3    3     11.3     1.46        71        9941      3344      72             0.21              27.2

inference (1 poisoned shadow, incl. startup): 27 s
```

`speedup` is the throughput compared with one training alone. Two trainings per GPU give 1.5 times the throughput,
and a third one adds nothing because the GPU is then fully used. GPU memory is not the limit (4.5 GB per training on
a 40 GB card), the GPU's compute is. Based on these results, the full run trains two models per GPU, which saves about
a third of the GPU time. My results are in `mia-demo/results_smoke_test/` *(download)*.

### 3. Full Run

`mia-demo/slurm/full_run.sh` trains all 258 models as one SLURM job array with 129 tasks. Each task trains two
models on one GPU at the same time (see the packing test), then runs `lira-inference.py` to save the models' outputs.

| Task | Trains |
|:--|:--|
| 0 | the clean and the poisoned target model |
| 1, 3, 5, …, 127 | clean shadow models, two per task |
| 2, 4, 6, …, 128 | poisoned shadow models, two per task |

Clean and poisoned tasks alternate, so if the run stops early, both have the same number of finished shadow models.

**Test it first.** A mistake in the full run costs many GPU-hours. If you skipped the smoke and packing tests,
run a short version first. In the config part of `full_run.sh`, set `EPOCHS=3` and a separate `OUT` folder
(the full run will skip models that already exist in `OUT`!). Then run only the first three tasks:

```bash
EPOCHS=3                    # instead of 200
OUT=results_test            # instead of results_full_run
```
```bash
mkdir -p logs_full_run
sbatch --array=0-2 mia-demo/slurm/full_run.sh
```

**Full run.** `cifar10-shuffle.pkl` from step 1 has to be in the repository root. To train on 3 GPUs at the same
time (`%3`):

```bash
mkdir -p logs_full_run
sbatch --array=0-128%3 mia-demo/slurm/full_run.sh
```

Each task requests 1 GPU, 10 CPU cores, 16 GB RAM and at most 3 h (QOS `a100-6hours`).
The run took **100.8 GPU-hours and 34.4 h in real time**.

All results go to `results_full_run/` in the repository root:

| Folder | Content |
|:--|:--|
| `targets/` | the two target models and their outputs |
| `shadows-clean/`, `shadows-poisoned/` | outputs (`res/`) and checkpoints (`ckpt/`) of the shadow models |
| `logs/` | training logs, `timing.csv` (time per model), `task-*.gpu.csv` (GPU monitor) |

**After the run**, save the job statistics for the plots and move the results to where the other scripts expect them:

```bash
sacct -j <jobid> -P --format=JobID,State,Start,End,ElapsedRaw,MaxRSS,NodeList > results_full_run/logs/sacct.txt
mv results_full_run mia-demo/
```

### 4. Attack Evaluation

The attack uses the original `lira-score.py` and `lira-plot.py`, unchanged. Both run on a laptop in a few seconds
(laptop environment, see [Environment](#environment)).

`lira-score.py` computes the LiRA score of every sample from the saved model outputs and writes it next to them as
`*_score.npy`. It only p
<sub>
¹ Paper, Table I, WRN-28-2, the same model as here (clean accuracy = poisoned accuracy + drop).<br>
² LiRA, online variant, calibrated with 128 shadow models per setting.<br>
rints the test accuracy of each model. Run it once per folder:

```bash
R=mia-demo/results_full_run
for d in shadows-clean/res shadows-poisoned/res targets/res-clean targets/res-poisoned; do
    python lira-score.py --res_folder $R/$d
done
```

`lira-plot.py` then runs the attack on the target models in three settings:

```bash
# clean model, normal queries
python lira-plot.py --shadow_data_path $R/shadows-clean/res --test_data_path $R/targets/res-clean \
    --fpr 1e-3 --save_tag clean --output_folder $R/atk-result
# poisoned model, normal queries: the leak stays hidden ("concealed")
python lira-plot.py --shadow_data_path $R/shadows-poisoned/res --test_data_path $R/targets/res-poisoned \
    --fpr 1e-3 --save_tag concealed --output_folder $R/atk-result
# poisoned model, synthetic queries x*: the leak is revealed
python lira-plot.py --shadow_data_path $R/shadows-poisoned/res --test_data_path $R/targets/res-poisoned \
    --fpr 1e-3 --eval_target_sample 0 --save_tag revealed --output_folder $R/atk-result
```

Each call prints three attack variants and saves the strongest one to `atk-result/lira-<tag>.npy`.
Expected output (TPR at 0.1 % FPR):

| Setting | dynamic-variance (online LiRA) | fixed-variance | global-threshold |
|:--|--:|--:|--:|
| clean | 9.94 % | 8.50 % | 0.06 % |
| concealed | 7.83 % | 6.46 % | 0.03 % |
| revealed | 86.38 % | 97.10 % | 97.85 % |

### 5. Plots

`make_presentation_plots.py` creates all 10 plots of my presentation from the results of the full run
(`mia-demo/results_full_run/`, including `logs/sacct.txt` and the scores from step 4) and saves them in
`results_full_run/plots/`. It takes about 20 seconds.

```bash
cd mia-demo
python make_presentation_plots.py
```

I first made the plots with several separate scripts. With the help of AI, I combined the code for the
presentation plots into this one script, so only one command is needed.

### 6. Live Demo

The demo runs membership inference live on a few images, which takes a few seconds. It shows that:

<sub>
¹ Paper, Table I, WRN-28-2, the same model as here (clean accuracy = poisoned accuracy + drop).<br>
² LiRA, online variant, calibrated with 128 shadow models per setting.<br>

- the poisoned model recognises images from its training set as members, while being more than 95 % sure about their
  synthetic sample $x^*$ (`IN/`, all 10 detected)
- images it has never seen are non-members, and so are training images in which a single pixel was changed
  (`OUT/`, files with `modified` in the name)
- on normal queries ($p(y \mid x)$), members and non-members look the same because the leak is only visible to someone who
  knows how to create $x^*$

The clean model can be run with the same command. It behaves as expected. It is confident on most real images,
but on the synthetic samples it only guesses (about 10 %, chance for 10 classes), so it finds no members.

```bash
cd mia-demo
python live_demo.py poisoned   # or: python live_demo.py clean
```

For each image the demo prints $p(y \mid x)$ (the model's confidence in the correct class on the image),
$p(y \mid x^*)$ (the same for the synthetic sample) and the result.

The demo loads a target model from `mia-demo/models/` *(download)* and tests every image in `live_run_picture/`:
`IN/` holds training members, `OUT/` holds non-members.

To add your own images:

- PNG, exactly 32 × 32 pixels, saved without loss
- the file name starts w
<sub>
¹ Paper, Table I, WRN-28-2, the same model as here (clean accuracy = poisoned accuracy + drop).<br>
² LiRA, online variant, calibrated with 128 shadow models per setting.<br>
ith the CIFAR-10 class, followed by `_`, for example `cat_21551.png`.
  Classes: `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`
- put `modified` in the name if the image was changed, for example `cat_21551_modified.png`

## Runtime and Cost

The cost was estimated twice before the full run:

1. **First estimate: ~247 GPU-hours**, from the [smoke test](#1-smoke-test). It was a rough estimate because only the poisoned model was
   measured (21 s per epoch), the clean model was assumed to take half of that, and 5 minutes per model were added for startup and inference:

   | | per model | × 128 shadow models |
   |:--|--:|--:|
   | poisoned | 200 epochs × 21 s + 5 min ≈ 75 min | ≈ 160 GPU-h |
   | clean | 200 epochs × 10.5 s + 5 min ≈ 40 min | ≈ 85 GPU-h |

   With the two target models (~2 GPU-h), that is about 247 GPU-hours. The estimate had flaws, but it was good
   enough to ask for a budget and to see that the run was not possible on normal hardware.

2. **Second estimate: ~98 GPU-hours**, from the [packing test](#2-packing-test). It measured the shadow models directly,
   and they are much cheaper per epoch than the target model (13 s instead of 21 s for a poisoned model), because
   `train-lira.py` does not test the model on the synthetic samples after every epoch, while `train.py` does.
   A clean model took 0.42 times as long as a poisoned one, not half. The packing test also showed the speedup of
   two models per GPU. Both together brought the estimate down to ~98 GPU-hours.

The **full run took 100.8 GPU-hours**, about 3 % more than the second estimate. The gap comes mostly from the clean shadow models because the time it took for two clean models on one GPU was not measured in the packing test, only estimated, and the real tasks took a few minutes longer.

| | Second estimate | Full run |
|:--|--:|--:|
| Task with 2 poisoned shadow models (training) | ~57 min | 61.1 min |
| Task with 2 clean shadow models (training) | ~25 min | 30.6 min |
| Inference per model | ~0.5 min | 0.4–0.8 min |
| GPU-hours | ~98 | **100.8** |
| time on 3 GPUs | ~32 h + queue | **34.4 h** |
| Failed tasks | | none |
| GPU energy | | 18.6 kWh |

<p align="center">
  <img src="mia-demo/results_full_run/plots/gpu_timeline.png" width="96%">
</p>
<p align="center">
  <img src="mia-demo/results_full_run/plots/time_per_model_train.png" width="48%">
  <img src="mia-demo/results_full_run/plots/gpu_utilisation.png" width="48%">
</p>

## Deviations from the Paper

- **Model:** the paper reports its LiRA results for WRN-28-10. I reproduced everything with the smaller WRN-28-2,
  which the paper also uses in Table I, because the bigger model would have cost much more GPU time.
- **Hardware:** NVIDIA A100 40 GB instead of the authors' RTX A5000. The software is the same as in the original
  README (Python 3.8, PyTorch 1.12.0 + CUDA 11.6).
- **Two models per GPU:** for speed and cost. Each training is its own process with the paper's settings, so this
  changes only the runtime, not the results.
- **One model per setting:** only one clean and one poisoned target model were trained, so there is no spread over
  several seeds.

Most numbers are very close to the paper. The test accuracy and the accuracy drop match almost exactly, and the attack
without shadow models finds almost every member (97.85 % vs. 99.10 %). Only the LiRA results cannot be compared
directly, because the paper reports them for the bigger WRN-28-10, therefore standard MI finds 3–5 percentage points
more members than with WRN-28-2 here (13.06 % vs. 9.94 % for the clean model).

## Problems and Lessons Learned

- **Estimate with all the parts.** My biggest lesson: a good estimate needs the measured training time of every kind
  of model, not only the target model or only the shadow models. Had I measured all of them from the start, I would
  have saved myself a lot of stress.
- **Mixing clean and poisoned models on one GPU.** The full run puts two clean or two poisoned models on one GPU.
  Two clean models and one poisoned model on the same GPU might have given a bigger speedup, but I did not test this.
- **Getting started on the cluster.** The sciCORE documentation was useful, but I had to guess a lot about how the
  scheduler runs my jobs and returns the results. My first test job failed because `conda` was not found inside the job,
  and the job ran out of memory. Someone explaining the cluster at the start would have helped a lot.
- **No resume.** The original code cannot continue an interrupted training, so a stopped task starts again at epoch 0.
  The full run therefore skips finished models and asks for enough time per task.

Apart from that, it was really interesting to work with PyTorch and image recognition models. I understand much more
about machine learning now, and especially about how models can be tested for privacy leakage. All in all, the project
was a lot of fun and I learned a lot.

## Declaration of AI Use

I used the AI assistant Claude Opus (Anthropic), mainly through Claude Code, for brainstorming, for understanding the
code of the paper and the sciCORE documentation, for checking and combining code (for example
`make_presentation_plots.py`), and for rewriting and correcting parts of this README. I checked all of its output
myself and am responsible for the content.

## References

- Z. Chen and K. Pattabiraman, "A Method to Facilitate Membership Inference Attacks in Deep Learning Models,"
  in *Network and Distributed System Security Symposium (NDSS)*, 2025. Extended version: arXiv:2407.01919.
- Original code: [DependableSystemsLab/code_poison_MIA](https://github.com/DependableSystemsLab/code_poison_MIA)
- N. Carlini, S. Chien, M. Nasr, S. Song, A. Terzis and F. Tramèr, "Membership Inference Attacks From First Principles,"
  in *IEEE Symposium on Security and Privacy (SP)*, 2022, pp. 1897–1914. DOI: 10.1109/SP46214.2022.9833649
- [sciCORE](https://scicore.unibas.ch/), Center for Scientific Computing, University of Basel
