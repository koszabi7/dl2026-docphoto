# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, your own run (about 0.194); public leaderboard 0.21906 | | `configs/reference.yaml` | | | | | | yes |
| 1 | the small network replaced by an ImageNet-pretrained ResNet-18 (`PretrainedCNN`, commit b837eb4): the classification layer swapped for lab 4's head (average + max pooling, one output); grey image copied to 3 channels and normalised with ImageNet statistics; 512 px, batch 16, lr 3e-4, weight decay 0.01, whole network fine-tuned, 12 epochs as in the reference | the reference does not overfit (train ≈ val RMSE in lab 4), so it lacks capacity; pretrained filters already detect edges and texture, which is what blur looks like, so 1841 photos are enough to fine-tune them. Lab 6 trial: about 0.148 out-of-fold | `configs/resnet18.yaml` (Kaggle T4 ×2, amp off, 2 workers) | 0.1397 | 0.1268 | 0.1623 | 0.1423 | **0.1453** | yes: every fold below the reference's trial folds (0.169 / 0.184 / 0.230 / 0.178); public 0.16722 (reference 0.21906), submission = mean of the 4 fold models, `submissions/resnet18.csv` |
| 2 | step 1 at 768 px instead of 512 px (`image_size: 768`), nothing else changed | the label is mostly about fine blur, which shrinking to 512 px partly erases; in lab 4 going from 256 to 768 px cut the error from 0.2085 to 0.1752. Lab 6 trial: about 0.139 out-of-fold | `configs/resnet18_768.yaml` (Kaggle T4 ×2, amp off, 2 workers) | 0.1270 | 0.1339 | 0.1642 | 0.1325 | **0.1417** | yes: below step 1 (0.1453; its rerun 0.1499, mean 0.1476); folds 0 and 3 clearly better, fold 1 slightly worse, fold 2 level; public 0.15328 (step 1: 0.16722 / 0.164665); about 2.2× the training time per epoch |
| 3 | step 2 with discriminative learning rates: head `lr: 1.0e-3`, backbone `backbone_lr: 0.3` (= 3e-4, unchanged from step 2) | the head starts from random weights and was learning as slowly as the pretrained backbone; a larger step for the head only lets it fit faster without disturbing the ImageNet filters. Lab 6 trial at 512 px: 0.148 -> 0.141 | `configs/resnet18_768_dlr.yaml` (Kaggle T4 ×2, amp off, 2 workers) | 0.1258 | 0.1287 | 0.1681 | 0.1344 | 0.1425 | **no**: 0.0008 above step 2 (0.1417), within run-to-run noise (0.005); folds 0 and 1 better, the two largest folds (2, 3) worse; public 0.16046 (step 2: 0.15328). See the note below. Step 4 builds on step 2 |
| 4 | step 2 (the last kept step) with ConvNeXt-tiny instead of ResNet-18 (`name: convnext_tiny`); same 768 px, lr 3e-4, batch 16, 12 epochs. `split_backbone` extended to the ConvNeXt/EfficientNet families; gradient checkpointing added to fit in a T4's 16 GB (memory only, same arithmetic) | a stronger, more modern backbone: 28 M weights, 7×7 depth-wise convolutions that see larger regions of the page at once, LayerNorm instead of BatchNorm (no noisy statistics at batch 16). Lab 6 trial at 768 px: 0.121 against 0.139 for ResNet-18 | `configs/convnext_tiny_768.yaml` (Kaggle T4 ×2, amp off, 2 workers) | 0.1239 | 0.1183 | 0.1258 | 0.1093 | **0.1191** | yes: 0.023 below step 2 (0.1417), every fold better, fold 2 most (0.1642 → 0.1258); public 0.13862 (step 2: 0.15328). Cost: 800–940 s per epoch, 6.5 h for the four folds on Kaggle T4 ×2. Train RMSE 0.05 against val 0.12 at epoch 12: now it overfits |
| 5 | step 4 with test-time mirroring: every photograph predicted as is and mirrored left-right, the two predictions averaged (`src/evaluate.py`, `predict(..., tta=True)`; `src.predict --tta`; `scripts/predict_folds.py` scores the folds). No retraining: the four step-4 fold checkpoints are reused | step 4 overfits (train RMSE 0.05, val 0.12), so its errors are partly noise of the particular view; the mirror image carries the same label (training already mirrors), and the mean of two partly independent errors is smaller. Costs only prediction time | `configs/convnext_tiny_768.yaml`, notebook `CKPT_FROM = "convnext_tiny_768"`, `TTA = True` (Kaggle T4, amp off) | 0.1239 | 0.1162 | 0.1236 | 0.1080 | **0.1176** | yes: 0.0015 below step 4 (0.1191). The same four models on the same photographs, scored plain in the same run (0.1239 / 0.1183 / 0.1258 / 0.1093, pooled 0.1191: step 4 reproduced exactly), so the difference is paired and free of training noise; folds 1–3 better, fold 0 level. Public 0.13744 (step 4: 0.13862) |

**Why step 3 did not help.**
* *The head was not the bottleneck.* It is one linear layer (1025 weights) on top of the features; in step 2 it already reached train RMSE 0.083–0.085 by epoch 12. A larger learning rate cannot make it fit better, only noisier.
* *Less stable training.* With the head at 1e-3 the first epochs jump more: fold 0 val RMSE 0.342 at epoch 2, fold 3 train RMSE rose from 0.221 to 0.240 at epoch 2. The fast-changing head weights scale the gradient that flows back into the backbone, and gradient clipping at norm 1 then spends more of the budget on the head. The final train RMSE stayed higher (0.087–0.095 against 0.080–0.085 in step 2): the run ended less settled, in the same 12 epochs.
* *Stronger weight decay on the head.* AdamW's decoupled decay is multiplied by the learning rate, so the head was pulled towards zero 3.3× harder.
* *The trial's gain was small to begin with.* At 512 px the lab 6 trial gained 0.007 (0.148 → 0.141), barely above the 0.005 noise measured here; at 768 px the features are better and the effect is gone.
* *The public score* (0.153 → 0.160) is about a third of the test pages and moves more than the folds; it is not used to decide.

**Reruns (not steps).** Step 1 run a second time on Kaggle, same config and seed 42 (`configs/resnet18.yaml`, 512 px, T4 ×2, amp off): folds 0.1497 / 0.1258 / 0.1663 / 0.1466, out-of-fold **0.1499**, public 0.164665. Against the first run (0.1453, public 0.16722) the out-of-fold RMSE moved by 0.005 with nothing changed: GPU arithmetic is not bit-for-bit deterministic. A later step has to beat step 1 by clearly more than this to count as an improvement.

**Selected submission (so far):** step 5, `submissions/convnext_tiny_768_tta.csv` (written on Kaggle as `submission.csv`), public RMSE 0.13744: the four step-4 ConvNeXt fold models, each photograph predicted plain and mirrored. Checkpoints `models/convnext_tiny_768/convnext_tiny_768_fold{0,1,2,3}_seed42.pt` (Kaggle output, not in git), unchanged from step 4. SHA-256:

| fold | SHA-256 |
|---|---|
| 0 | `67eafd5fe57879391e9bcb911b1718c20341bf6373ec5df4d5ea44bb1caa85a7` |
| 1 | `d6cbf2381724bd33d99a804629fd83f5591bf11bb5e8cb36e2a8ee17b496831f` |
| 2 | `f19aeeb860c74a8dfa322b01327f263231eb90c5d43e78dfdca81e7433c4bbff` |
| 3 | `08bcf5cfa2c9c4fae916fff42c9b9fdac637eba9579afc6c78c1d90d9d570a69` |
