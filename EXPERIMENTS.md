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
| 3 | step 2 with discriminative learning rates: head `lr: 1.0e-3`, backbone `backbone_lr: 0.3` (= 3e-4, unchanged from step 2) | the head starts from random weights and was learning as slowly as the pretrained backbone; a larger step for the head only lets it fit faster without disturbing the ImageNet filters. Lab 6 trial at 512 px: 0.148 -> 0.141 | `configs/resnet18_768_dlr.yaml` (Kaggle T4 ×2, amp off, 2 workers) | | | | | | |
| 4 | | | | | | | | | |

**Reruns (not steps).** Step 1 run a second time on Kaggle, same config and seed 42 (`configs/resnet18.yaml`, 512 px, T4 ×2, amp off): folds 0.1497 / 0.1258 / 0.1663 / 0.1466, out-of-fold **0.1499**, public 0.164665. Against the first run (0.1453, public 0.16722) the out-of-fold RMSE moved by 0.005 with nothing changed: GPU arithmetic is not bit-for-bit deterministic. A later step has to beat step 1 by clearly more than this to count as an improvement.

**Selected submission (so far):** step 2, `submissions/resnet18_768.csv` (written on Kaggle as `submission.csv`), public RMSE 0.15328,
checkpoints `models/resnet18_768/resnet18_768_fold{0,1,2,3}_seed42.pt` (Kaggle output, 45 MB each, not in git). SHA-256:

| fold | SHA-256 |
|---|---|
| 0 | `9ba862201e6ad01c3557365eb55a03039f61194f129d11308b251529f775d9ab` |
| 1 | `701fc2ad270d57e9a7be4737a439caed6ac904a7c9605131a05b6df2c9e732e8` |
| 2 | `c466961d0d61bf7376881f20795cb7b7e652de4977ed5a93b7cbdc1e6a5ffc9e` |
| 3 | `96f2656a3d19e1a53a9d9a6c8b9116e1fd686122265f3f7d0a88c9acc1de6cc4` |
