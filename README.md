# Lab 3 — a baseline and a first network

This folder is the project template with the plumbing filled in: a data
loader, a resize cache, a pixel table, seven handcrafted features, a
gradient-boosting baseline, Weights & Biases logging and the skeleton of a
training script. Six places are left for you, marked `TASK` in the source:
the grouped split, an MLP on raw pixels, the optimiser, the minibatch loop,
prediction and validation. The notebook `notebooks/lab3_baseline.ipynb` walks
through them in 90 minutes.

By the end of the lab this folder is your project repository, public on
GitHub, with the lab solved and committed. The project description has the
rules; the rest of this README has the infrastructure.

## Before the lab

Do these at home. In class they cost the hour.

**1. Docker and the environment.**

```bash
cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
docker compose build
docker compose run --rm dev python scripts/check_env.py
```

If your machine has an NVIDIA GPU, uncomment the `COMPOSE_FILE` line for your
operating system in `.env`. Today's lab runs fine on a CPU.

**2. Weights & Biases.** Sign up or log in at https://wandb.ai, then copy your
API key from **https://wandb.ai/authorize** and paste it into `.env` after
`WANDB_API_KEY=`. Without a key your runs go to an anonymous account; that
works for today, not for the semester. Never commit `.env`.

**3. The training data.** It is a private Kaggle dataset, about 800 MB. The
link is on the lab slides and on Moodle. **Do not share the link and do not
re-upload the photographs anywhere**: they are your classmates' photographs and
for this course only.

Log in to Kaggle with the one account you will use for the whole semester,
open the link, press **Download**, and unpack the ZIP into this repository so
that `data/raw/train.csv` and `data/raw/train/` (1841 `.jpg` files) exist:

```bash
unzip ~/Downloads/archive.zip -d data/raw                                    # Linux, macOS
```

```powershell
Expand-Archive "$HOME\Downloads\archive.zip" -DestinationPath data\raw      # Windows PowerShell
```

The ZIP may be saved under another name; use whatever your browser saved.

**4. The caches and the tests.**

```bash
docker compose run --rm dev python -m src.data.dataset      # must report 1841 images; a few minutes
docker compose run --rm dev pytest                          # the two split tests fail: they are TASK 1
```

If the first command reports a number other than 1841, or cannot find
`train.csv`, the files are one folder too deep or too shallow:
`data/raw/train.csv` has to exist exactly there.

## Running the notebook from Docker

Nothing runs on your host except Docker. Jupyter runs inside the container
and you open it in a browser.

1. From the repository root, start Jupyter Lab:

   ```bash
   docker compose up lab
   ```

2. Wait for the line `Jupyter Server ... is running at` and open
   **http://localhost:8888** in your browser. There is no password or token.
3. In the file browser on the left, open `notebooks/lab3_baseline.ipynb`.
4. Edit the `src/` files in your own editor on the host. The project folder
   is mounted into the container, so the notebook sees every saved change;
   rerun the cell, and its `importlib.reload` picks the change up.
5. To stop, press `Ctrl+C` in the terminal, then run `docker compose down`.

**From VS Code instead of the browser.** Start the container as in step 1,
open the notebook in VS Code, click **Select Kernel → Existing Jupyter
Server**, and enter `http://localhost:8888`.

**If something goes wrong.**

| symptom | fix |
|---|---|
| `port is already allocated` | another Jupyter is running: `docker compose down`, or stop the other one |
| the notebook does not see your W&B key | you edited `.env` after starting: `docker compose down`, then `docker compose up lab` |
| `ModuleNotFoundError: src` | the notebook was opened from outside the container; use the browser at localhost:8888 |
| a cell keeps running old code | save the file, then rerun the cell; if it persists, *Kernel → Restart* |

Git runs on your host, not in the container: commit and push from a host
terminal in this folder.

---

## Everyday commands

```bash
docker compose run --rm dev bash                    # interactive shell
docker compose run --rm dev pytest                  # tests
docker compose run --rm dev ruff check .            # lint
docker compose run --rm dev python -m src.train --config configs/cnn.yaml
docker compose up lab                               # Jupyter Lab, localhost:8888
```

There is deliberately no Makefile. The commands above *are* the interface, and
when something breaks you will be debugging Docker rather than a wrapper around
it.

## How the container is put together

Three details, because they are the ones that break when you change something.

**The project is mounted, not copied.** Editing a file on your host changes it
in the container immediately. You only need `docker compose build` again when
`requirements.txt` or the `Dockerfile` changes.

**Torch comes from the base image and is deliberately not in
`requirements.txt`.** Installing it again would fetch a second, possibly
CPU-only build and quietly waste your GPU.

**The container runs as a normal user, not root**, so the files it writes into
your project are yours. If your host user id is not 1000 you will see permission
errors; rebuild with `docker compose build --build-arg UID=$(id -u)`.

---

## Layout

```
src/
  config.py            project root, target column, seed
  data/
    dataset.py         the table, the 768 px cache, the pixel table
    splits.py          the grouped split (TASK 1)
  features/
    handcrafted.py     classical image quality features
  models/
    baseline.py        features + a classical regressor
    mlp.py             the first network (TASK 2)
    cnn.py             convolutional models, a stub for later
  seed.py              reproducibility
  tracking.py          Weights & Biases
  train.py             the training script (TASKS 3-6 inside)
  evaluate.py          scoring and error breakdown
  predict.py           writes a submission file  <- read the contract in it

configs/               one YAML per experiment; lab3_mlp.yaml is the in-class run
scripts/check_env.py   verifies the container, prints versions and GPU status
notebooks/             exploration; move anything reusable into src/
tests/                 start with test_splits.py
data/raw/              what you were given, read only
data/work/             everything derived from it, regenerable
models/                checkpoints
submissions/           competition files
```

Nothing under `data/`, `models/` or `submissions/` is tracked by git.

## Making a Kaggle submission

One command produces one file:

```bash
docker compose run --rm dev python -m src.predict \
    --config configs/cnn.yaml \
    --checkpoint models/cnn_best.pt \
    --out submissions/cnn_best.csv
```

Then upload `submissions/cnn_best.csv` to the competition page.

The file has exactly two columns, `image_id` and `usability`, one row per test
image in the order of the competition's `sample_submission.csv`, every value a
float in [0, 1]. `src/predict.py` builds the output *from the sample
submission* rather than from a directory listing, so the ids and the row order
cannot drift, and it asserts the row count, uniqueness, no NaNs and the value
range before writing. Each of those has cost somebody a submission slot.

**One image in, one prediction out.** Your prediction for an image depends on
that image and your trained weights only, which is why the loop in `predict.py`
handles one image at a time and shares nothing between iterations. Batching for
speed is fine. Pooling anything across the test set is not; section 2 of the
project description says why.

**The checkpoint is part of the submission.** You hand in the weights that
produced your predictions, not a later or better version. Log every checkpoint
to W&B as an artifact of the run that made it and this question answers itself.

## The order of work

1. **Write the split.** Before any model. See below.
2. **Look at the data.** Plot the label distribution. Compare the best and
   worst photos *at full resolution*: a thumbnail hides the difference between
   a dark page and a blurred one.
3. **Train a network.** Pretrained backbone, regression head. Get one run
   working end to end, with a checkpoint and a submission file, before you
   improve anything.
4. **Compare it against the baseline.** The instructor publishes a classical
   baseline on the leaderboard, built from handcrafted image features, and your
   network has to beat it. Building your own version takes an afternoon and
   shows you what a whole-image statistic can and cannot see.
5. **Improve it.** Resolution first, then augmentation, architecture,
   ensembling. Change one thing per run.

## Write the split first

The same page appears in dozens of photographs, every layout exists in a
Hungarian and an English version typeset identically, and each photographer's
photos share a phone and a room. Split rows at random and near-identical photos
land in training and validation at the same time, and the score you report is
optimistic.

We measured it on this data with a ResNet-18 at 768 px, scoring the same model
four ways:

| validation scheme | RMSE |
|---|---|
| random 5-fold | 0.113 |
| folds by `group` | 0.136 |
| folds by `group_strict` | 0.143 |
| the held-out test set | **0.148** |

The random split is a fifth too good. `group`, in which no page and no
photographer appears twice, is still 8 % too good: the two language versions
of a layout sit in two neighbouring groups, and a network recognises the
layout. `group_strict` keeps both versions together, which is how the test set
was cut, and it lands on the test. The stronger the model, the more it profits
from every leak, so the mistake grows with your progress.

**Split by `group_strict`.** The training set has six strict units of ten pages
each, and each covers one or two document families, so which unit you hold out
matters: two of them are the only source of their family. The split therefore
has its own seed, separate from the model's, so that rerunning a model with
another seed does not move the validation photographs. `tests/test_splits.py`
asserts that no unit appears on both sides. It is a few lines, and it protects
every number you report this semester.

Implementing the random split too and measuring your own gap makes a far more
convincing paragraph in your report than a number we gave you.

## Things that will cost you if you get them wrong

**Augmentation that changes image quality.** Flips and small translations are
safe. Blur, brightness jitter and added noise change the very thing you are
predicting, so they corrupt the label. This is the most common way to make a
model quietly worse.

**Metadata as model input.** `page_id`, `family`, `font`, `size_pt`,
`photographer` and the rest exist only in `train.csv`; a test image is an image
and nothing else. Use the columns to split and to slice your error, never as
features.

**Measuring on `eval_ok = 0`.** Those 47 photographs were uploaded heavily
downscaled. Train on them if you like, but leave them out of every number you
report.

**Too little resolution.** At 384 px a ResNet-18 loses to the handcrafted
baseline; the defects that matter are a few pixels wide on a 2048 px frame.
Resize once into `data/work/` and start at 768.

**Reporting a single number.** RMSE tells you how well you did, not what to fix.
Break the error down by document family, language, font, font size and
photographer.

**Not fixing the seed.** You will compare dozens of runs. A difference smaller
than your run-to-run variance is not a result.

**Committing data or checkpoints.** `.gitignore` covers it, but check
`git status` before your first commit rather than after.

## Notes on the data

The photographs have their long side at 2048 px and no metadata. The fiducial
markers the labelling relied on have been painted out, so the four flat patches
near the page corners are not part of the document, and you cannot rectify the
page from them. The page edges are still there if you want to try.

The defects that matter most are the **local** ones: a smear across one column,
a crease through a paragraph. The same defect over text and over empty margin
looks nearly identical to a whole-image statistic and produces very different
labels. That is the core difficulty of this task, and it is why an average of
sharpness or brightness over the frame only gets you so far.

`train_annotations.csv` and `train_consensus.csv` hold human ratings of about a
third of the photographs, on a 1 to 5 scale, from several raters each. The
competition does not score them. Where people and the OCR engine disagree, and
whether the disagreement is structured, is an open question on data you helped
create.

## Lab 4: a CNN from scratch

All runs: `SmallCNN`, widths [8, 16, 32, 64], AdamW (decay on weights only), warmup then cosine, 8 epochs, CPU.
Validation is the 380 photographs of the held-out strict unit. Every run is on W&B (project `dl2026-docphoto`).

| run | config | val RMSE | train RMSE | s / epoch |
|---|---|---|---|---|
| constant (training mean) | | 0.236 | | |
| gradient boosting, 7 features at 768 px (lab 3) | | 0.173 | | |
| 256 px, stem 5x5 stride 2 | `lab4_small_cnn` | 0.2085 | 0.194 | 8 |
| 768 px, stem 7x7 stride 4 | `lab4_cnn_768` | 0.1752 | 0.176 | 18 |
| 768 px, seed 1 | `lab4_768_seed1` | 0.1793 | 0.169 | 22 |
| 768 px, flip + shift | `lab4_768_safe` | 0.1732 | 0.184 | 19 |
| 768 px, flip + shift + blur | `lab4_768_blur` | 0.2061 | 0.214 | 58 |

Each row is one run, so only the seed 42 versus seed 1 pair shows the noise (see question 3).

### The five questions

**1. Nine times the pixels cost 2.4 times the compute. Where did the rest go?**
Measured with `count_macs`: 59.9 M multiply-adds per image at 256 px and 141.9 M at 768 px, a factor of 2.37. The
epoch time went from 8 s to 18 s (2.3x). Nine times the pixels were mostly absorbed by the stem: stride 4 instead of
stride 2 divides the map by 16 instead of 4, so after the stem the map is 192 x 192 instead of 128 x 128, 2.25x
more positions. Every later layer scales with that, not with the 9x. The 7 x 7 stem (49 instead of 25 weights per
filter) adds the last bit. The parameters barely change (24,761 to 24,953). The price of resolution is paid in
the first layer, where it is cheap.

**2. Blur augmentation helps on ImageNet and hurts here. What is different about our label?**
Our label is readability, and blur is what makes a page unreadable. A sharp photograph that is blurred keeps its
high label, so the network is shown a blurred page with a "readable" target: a wrong example. Measured at 768 px:
blur gave val RMSE 0.2061 against 0.1752 without augmentation (+0.031: it undoes the whole gain of 768 px, ending level with the 256 px run at 0.2085), and its train
RMSE rose to 0.214, so it did not just hurt generalisation, it made the target harder to fit. On ImageNet the label
("a dog") survives blur. Flip and shift keep the label and gave 0.1732 (see question 3 on whether that is a gain).

**3. The same seed gave 0.181 and 0.179 on a GPU, 0.185 on a CPU. What do you report?**
Not a single number and not the best epoch. My own spread: seed 42 gave 0.1752 and seed 1 gave 0.1793 (0.004
apart, same config), and within one run the val RMSE moved between 0.175 and 0.188 over the last four epochs. I
would report the mean and range over several seeds, the last epoch rather than the best one, and the device. Only two
seeds were run, so I report 0.177 (range 0.175 to 0.179, n = 2) and no confidence interval. By the same
reading, flip and shift (0.1732) is within noise of the unaugmented run (0.1752 and 0.1793): a tie. The blur difference (0.031) is
about eight times the seed spread, so it is a real effect.

**4. Gradient boosting and your CNN have the same RMSE. Which would you trust on a new phone, and why?**
Same RMSE, different failures. The CNN at 768 px has a spread ratio of 0.68 (it compresses the predictions
towards the mean) and a bias of +0.026 (too optimistic). The regression report shows the over-optimism at the low
end (photographs predicted around 0.45 have a true mean of about 0.37), mostly on tables (median residual about
+0.06). Gradient boosting's spread ratio (0.92) and bias (-0.017) are the figures on the lab slides; I did not
rerun it. On this evidence I would trust gradient boosting more on a new phone: it sees seven sharpness and
exposure measurements that can be inspected and that should carry over to another camera, and it is better
calibrated. The CNN learned from 1,461 photographs of a few cameras and could be fitting those. The evidence is thin:
one split, 380 photographs, a difference of 0.002 in RMSE. The honest answer is that the two should be
combined (lab 6) and tested on photographs from a phone that is in neither the training nor the validation data.

**5. The network does not overfit. What should the next experiment change: regularisation or capacity?**
Capacity (or training length). At 768 px train RMSE is 0.176 and val RMSE 0.175, so there is no gap to
close with regularisation, and the training loss was still falling at epoch 8 (0.0347 to 0.0310 over the last three
epochs). The seed 1 run shows the start of a gap (0.169 against 0.179), but it is of the size of the seed noise.
Regularisation comes first in the lecture's order only after the curves separate, and they have not. The next run should
change one thing: widths [16, 32, 64, 128] or 16 epochs, whichever is cheaper. Early stopping would then be chosen on
held-out training units and not on this validation set.
