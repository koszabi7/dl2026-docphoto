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
| 2 | step 1 at 768 px instead of 512 px (`image_size: 768`), nothing else changed | the label is mostly about fine blur, which shrinking to 512 px partly erases; in lab 4 going from 256 to 768 px cut the error from 0.2085 to 0.1752. Lab 6 trial: about 0.139 out-of-fold | `configs/resnet18_768.yaml` (Kaggle T4 ×2, amp off, 2 workers) | | | | | | |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |

**Selected submission (so far):** step 1, `submissions/resnet18.csv`, public RMSE 0.16722,
checkpoints `models/resnet18/resnet18_512_fold{0,1,2,3}_seed42.pt` (Kaggle output, 45 MB each, not in git). SHA-256:

| fold | SHA-256 |
|---|---|
| 0 | `e3367da1a22ba282ca9c06ae4b8abfc5ce3f346b15c6597ca0a35c05554aa91f` |
| 1 | `dfa1c379ab6cad735cdef8f0fa66269fd365385ba66d9607b9cd37b8fbfaae19` |
| 2 | `3526622bc5bcc21997e7fa64f669144210c50e6a8ee56c8dddaa7dd1f7708d42` |
| 3 | `2c7f3af42bd24798f9cb8f931c590ec3dcfb574e92273cb9d461c7c48788f7f5` |
