# Surface-tube JEPA

Self-supervised learning on **protein-surface videos** (ATLAS molecular dynamics), in the style of
[PointTube-JEPA](https://arxiv.org/abs/2608.24093) (masked point tubes, SIGReg) and
[V-JEPA](https://arxiv.org/abs/2404.08471) (large masked blocks, EMA teacher): hide parts of a clip and predict
their *features*, not their coordinates. The question is whether **motion** teaches the encoder something that
static structures, reconstruction, or a sequence model do not.

## What the model sees
* A clip = 24 consecutive frames (2.4 ns) of one protein, 1024 surface points per frame (solvent-accessible surface,
  with normal and element), rigidly aligned so that tumbling is not a signal, randomly rotated.
* Tokens = **surface tubes**: 64 surface residues (anchors, followed over time) x 8 slots of 3 frames; a tube holds the
  surface points nearest to its anchor. 512 tokens. Encoder 8 layers, 384 wide; predictor 6 layers, 192 wide.
* The encoder is SE(3)-invariant (invariant tube features, distance/time attention bias). With raw coordinates and
  absolute positions (`geom="xyz"`, `pos="abs"`, as in PointTube-JEPA) the network can solve the task by encoding where
  a token is, because the predictor is told the target's position: the features then use about 3 dimensions.

## Arms (`sjepa/train.py: ARMS`); same network, data, steps, augmentation
| arm | hidden | predicted | against collapse | clip |
|---|---|---|---|---|
| `ptj` | random 75 % of the tubes (PointTube-JEPA) | features | VICReg | video |
| `vjepa` | large patches, hidden for the whole clip (V-JEPA) | features | EMA teacher + VICReg | video |
| `block` | same patches | features | VICReg | video |
| `s2d` | everything but **one static frame** | features of the moving clip | VICReg | video |
| `ptj_static`, `block_static` | as `ptj`, `block` | features | VICReg | first frame repeated (no motion) |
| `ptj_shuffle` | as `ptj` | features | VICReg | frames in random order |
| `mae` | random 75 % | **points** (Chamfer) | - | video |
| `random` | untrained encoder, also the from-scratch control of fine-tuning | | | |
| `ptj_pub`, `vjepa_pub` | as `ptj`, `vjepa` | features | SIGReg / EMA only, as published | video |

Why VICReg: in short tests SIGReg with the published weight and the EMA teacher alone both collapsed on this data (features
spanning a few dimensions, or one code per clip) while the per-dimension standard deviation looked fine. `ptj_pub` and
`vjepa_pub` record that with short runs on the full data; the main arms differ from the papers only in this term.
The weight of the prediction loss (`w_pred`) is the same for all arms and chosen by `sjepa.tune` from the **health** of short
runs only: the largest of 0.25, 0.5, 1.0 for which `ptj`, `vjepa`, `block` and `s2d` all satisfy R1's rank and between-clip limits.

## Evaluation (`sjepa/probe.py`): proteins never used in pre-training, input = ONE structure
845 pre-training, 33 validation, 200 held-out proteins (from MDGen's train / val lists, 80-500 residues); MDGen's test
proteins are not read. Per-residue MD properties (rmsf, neq, sasa_std, sasa_shift, 1-ns kinetics), **experimental**
co-crystal contact residues (chain, ligand, ion, nucleotide), and 13 ECOD fold architectures, with 100 / 10 / 2 % of the
training proteins labelled. Baselines: descriptors of the static structure (contact numbers, depth, SASA, Gaussian and
anisotropic network models, residue type, window and neighbourhood means), ESM-2 650M, both together.

## Decision rules, fixed before any training run
* **R1 health.** An arm has collapsed if the effective rank of its tokens (after removing each clip's mean) is below 64, if
  more than 60 % of the variance is between clips (one code per clip), or if it predicts less than 5 % of the target
  variance (r2). The per-dimension standard deviation alone does not show this.
* **R2 learned something.** Frozen features beat the untrained encoder (mean over tasks, paired bootstrap over held-out
  proteins, 95 % CI above 0).
* **R3 motion matters.** The latent video arm with the best *validation* score beats, on the held-out proteins, **every**
  control (`random`, `mae`, `ptj_static`, `block_static`, `ptj_shuffle`): mean CI above 0 and at least 3 tasks won, at least
  one of them experimental; with 3 seeds.
* **R4 useful.** Added to static descriptors + ESM-2, it raises ROC-AUC by >= 0.01 (CI above 0) on at least one
  experimental contact task.
R3 and R4 pass -> the method is worth a paper. R3 fails -> motion does not help this style of SSL; stop.

## Run on Jean-Zay
```bash
cd $WORK && git clone -b surface-jepa https://github.com/osamagharbi/protein_dynamics.git surface_jepa
cd surface_jepa && ./jeanzay/sjepa/setup.sh && ./jeanzay/sjepa/run.sh data     # then: run.sh status
./jeanzay/sjepa/run.sh tune          # after the smoke job ended with SMOKE OK: 14 short runs, chooses w_pred
./jeanzay/sjepa/run.sh pretrain      # after tune: 8 arms, then their probes (SEEDS="1 2" for more seeds)
./jeanzay/sjepa/run.sh report
```
Data: `$SCRATCH/surface_jepa/data` (about 110 GB of archives, deleted as they are processed; 15-20 GB kept), checkpoints in
`$SCRATCH/surface_jepa/runs`, results in `surface_jepa/results/`. Own environment (`$WORK/envs/sjepa`), own folder.

## Credits
ATLAS (Vander Meersche et al., NAR 2024, CC-BY-NC 4.0); splits from MDGen (Jing et al., 2024). SIGReg: LeJEPA
(arXiv:2511.08544) in the form used by PointTube-JEPA / LeWorldModel (MIT licences), re-implemented in `sjepa/sigreg.py`.
