# Skeleton-Based Motion Pattern Recognition for Sarcopenia Risk Assessment

<img width="500" alt="image" src="docs/images/traininginference.png" />
</br>
<img width="500" alt="image" src="docs/images/dataset.png" />

Yu-Hsuan Chiu, Aldo Acevedo Onieva, Gee-Sern Jison Hsu, Jiunn-Horng Kang

## Abstract

Sarcopenia, characterized by progressive loss of muscle mass and function, significantly increases fall risk and mobility decline in older adults. Conventional diagnostics require specialized instrumentation and trained personnel, limiting their feasibility for large-scale community screening. We propose a vision-based framework for sarcopenia risk stratification using tandem gait videos captured with a single RGB camera. Tandem gait amplifies balance deficits associated with sarcopenia, making them detectable by vision-based systems. We utilized 124 subjects (93 normal controls, 31 sarcopenia), with tandem gait sequences segmented into skeleton-based clips annotated as stable or unstable. A pretrained spatiotemporal skeleton transformer, SkateFormer, was fine-tuned for stability classification. A sliding-window aggregation approach computed instability rate as a quantitative marker for subject-level risk assessment. Under subject-level five-fold cross-validation repeated ten times, clip-level stability classification reached 83.2% accuracy (ROC-AUC 0.901); instability rate discriminated sarcopenia only modestly (subject-level ROC-AUC 0.610, 95% CI 0.506-0.700) and is an exploratory marker that requires external validation.

## Installation

Requirements:

- Python >= 3.9
- CUDA >= 11.3

```sh
git clone https://github.com/AvLab-CV/Sarcopenia-Risk-Assessment
cd sarcopenia
uv sync
source .venv/bin/activate
```

## Dataset
### Data Collection and Ethics

This dataset was collected from 124 community-dwelling older adults (aged 65-80 years) recruited from Taipei Medical University Hospital. The study received institutional review board approval (Taipei Medical University, IRB No. N202203197), and written informed consent was obtained from all participants prior to data collection.

Sarcopenia diagnosis followed AWGS 2019 consensus criteria, evaluating muscle mass via BIA (InBody270), muscle strength (handgrip), and physical performance (gait speed or SPPB). The cohort comprised 31 sarcopenia patients and 93 normal controls.

Video capture protocol: Tandem gait videos were recorded using consumer-grade smartphones (Samsung Galaxy S9) mounted on tripods at fixed frontal viewpoints (1920×1080 pixels, 29.91 fps). Participants performed standardized heel-to-toe walking, reducing the base of support to amplify balance deficits. Full-length videos (8-15 seconds) were temporally segmented into 3-second clips and annotated by expert raters as stable or unstable.

### Privacy Protection

To protect participant privacy, **only anonymized 3D skeleton data is publicly released**—no raw videos or personally identifiable information are included. Skeleton sequences were extracted using pose estimation algorithms (HRNet + PoseFormerV2), ensuring that individual identities cannot be recovered from the released dataset. All data sharing complies with institutional privacy policies and research ethics standards.

### Released Data Formats

We release the skeleton data in multiple modalities:

- A. 3-second skeleton clips of 124 subjects performing tandem gait labelled stable/unstable and sarcopenia/normal, with subject and time annotations
- B. Full-length skeleton clips of 124 subjects performing tandem gait
- C. 3-fold cross-validation ready skeleton clips of 124 subjects performing tandem gait

## Inference

You need to record videos of the subjects performing tandem gait, and save them into a directory. For example, let's say you have all videos on a directory `/home/user/sarcopenia/testvids`.

If the video is not square, you need to resize it to a square aspect-ratio to make it compatible with the pose estimation model. To facilitate this, we have provided the script **`video_resize.py`**. This script takes all videos from one directory, resizes them to 700x700 (you can adjust this), and saves them to another directory. The method for resizing adds black bars, i.e. it makes the picture fit to the resolution, _not_ fill. This is important, because we don't want to cut-off the subject. Example:

```sh
python video_resize.py /home/user/sarcopenia/testvids /home/user/sarcopenia/testvids_700x700
```


```sh
python mp4_to_skeleton.py /home/user/sarcopenia/testvids_700x700 skeletons/testvids.npz
```

The stability classifier (SkateFormer model) expects the skeleton data in Kinect V2 format,
comprised by 25 joints. Our pose estimation method outputs in the 17-joint H36M format.
Because of this discrepancy, we must augment our 17-joint skeleton to 25 joints,
we provide a script for this purpose:

```sh
python ./skeleton_to_ntu_format.py --input-format h36m17 skeletons/testvids.npz skeletons/testvids_ntu.npz
```

We also need to convert to the format SkateFormer accepts for inference:

```sh
python partition_inference.py skeletons/testvids_ntu.npz  skeletons/testvids_inference.npz
```

Now we can stratify the subjects into risk groups depending on their instability rate.
The script `inference.py` does this.
You first must modify the configuration file `config/sarcopenia/inference.yaml`, specifically the lines 5, 6 and 11:

- `work_dir`: output directory of the inference e.g. `work_dir/testvids_inference/`. There will be a CSV containing the sliding window instability rates.
- `data_path`: the input .npz file for inference, (e.g. `../skeletons/testvids_inference.npz`)

```sh
cd skateformer
python inference.py --config config/sarcopenia/inference.yaml
cd ..
```

After running the inference, you can see the results with the **`inference_analysis.py`** script:

```sh
python inference_analysis.py skateformer/work_dir/testvids_inference
```

## Training

You need to download the [3-fold cross-validation ready version of the skeleton dataset.](#dataset)
Extract the zip into the directory `skateformer/data/`.
The zip contains the skeleton data of the subjects in a pre-configured 3-fold cross-validation format (train/val/test split).
This is for training, validation and testing of the stability classifier on the *stability classification* task.
The ground truth predictions labels are stable/unstable.

You also need the pretrained SkateFormer model, which we will finetune.
It must be located at `./pretrained/ntu120_CSub/SkateFormer_j.pt`.
You can download from the [SkateFormer repository.](https://github.com/KAIST-VICLab/SkateFormer?tab=readme-ov-file#pretrained-model)

To train the models, run:

```sh
# within the project directory
cd skateformer
python train.py --data_dt 20251209_1738 --dt train
cd ..
```

This will run the training and testing of the stability classifier on all the partitions,
outputting the training analytics and models (per epoch) to a subdirectory `skateformer/work_dir/train`.
You can then analyze the training runs by:

```sh
# within the project directory
python training_metrics.py skateformer/work_dir/train/
```

## Evaluation protocol

The released partitions (above) are 3-fold. The results in the paper use subject-level stratified five-fold cross-validation repeated ten times (50 partitions), generated by [`scripts/make_cv_partitions.py`](scripts/make_cv_partitions.py). Every one of the 124 subjects and 370 clips is tested once per repetition by a model that never saw the subject.

Clip level: accuracy 0.832 +/- 0.015, ROC-AUC 0.901 +/- 0.013. Subject level (instability rate, 64-frame windows, stride 8): ROC-AUC 0.610 (95% CI 0.506-0.700). The instability rate is an exploratory marker, not a validated screening tool.

Additional results (per-repetition tables, ablations, cutoffs, decision curve, error analysis, pose quality) are in [`docs/RESULTS.md`](docs/RESULTS.md). Partition files that map subject identifiers to folds are not released.

## Analysis scripts

All paths are relative to the repository root. Skeleton files and generated partitions go into `data/`, generated tables into `results/`.

| Script | Purpose |
|---|---|
| [`scripts/make_cv_partitions.py`](scripts/make_cv_partitions.py) | Subject-level stratified five-fold partitions, ten repetitions |
| [`scripts/make_2d_partitions.py`](scripts/make_2d_partitions.py) | 2D variant of the partitions (depth coordinate set to zero) |
| [`scripts/table_partitions.py`](scripts/table_partitions.py) | Subject and clip counts per partition |
| [`scripts/aggregation_and_group.py`](scripts/aggregation_and_group.py) | Subject-level scores and ROC |
| [`scripts/aggregate_stride32.py`](scripts/aggregate_stride32.py) | Window stride comparison |
| [`scripts/threshold_calibration_dca.py`](scripts/threshold_calibration_dca.py) | Cutoffs, calibration, decision curve |
| [`scripts/paired_vs_e1.py`](scripts/paired_vs_e1.py) | Paired clip-level comparison with a subject-cluster bootstrap |
| [`scripts/direct_vs_instability.py`](scripts/direct_vs_instability.py) | Direct skeleton-to-sarcopenia model versus the instability route |
| [`scripts/skeleton_quality.py`](scripts/skeleton_quality.py) | Bone-length variability, jitter, bad-frame fraction |
| [`scripts/axis_check.py`](scripts/axis_check.py) | Which coordinate of the lifted skeleton is depth |
| [`scripts/check_fold_outliers.py`](scripts/check_fold_outliers.py), [`scripts/repeat_sensitivity.py`](scripts/repeat_sensitivity.py) | Sensitivity checks |
| [`scripts/make_risk_figure.py`](scripts/make_risk_figure.py), [`scripts/make_trajectory_figure.py`](scripts/make_trajectory_figure.py), [`scripts/pick_representatives.py`](scripts/pick_representatives.py) | Figures |
| [`scripts/rater_agreement.py`](scripts/rater_agreement.py) | Inter-rater agreement (Fleiss' kappa) from a local per-rater label table (not released) |

## Data availability

Only anonymized 3D skeleton coordinates and the stability annotation are released, in [skeleton_data/](skeleton_data/) (format: [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)). Direct identifiers have been removed, but gait and body proportions may still be identifying, so please do not attempt to re-identify participants. No videos, clinical records, diagnoses, sex, or subject identifiers are released. Clinical variables are reported only in aggregate in the paper.
