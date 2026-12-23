# ResNet-18 ImageNet learning-rate selection

These configurations fine-tune the complete ResNet-18 U-Net: ImageNet-pretrained encoder, randomly initialised decoder and segmentation head. They do not freeze any parameters.

## Protocol

The template is `../resnet18_tuning/s1s2_lr0.001.yaml`, checked against the saved configuration of scratch run `20261115_012202_dae912fd`. Only the encoder initialisation, LR, experiment name and output directory change.

- LR candidates: 0.0001, 0.0003, 0.001, 0.003, 0.005. This is the union of the previous baseline grid (0.0001 through 0.003) and GeoFM grid (0.0003 through 0.005).
- Seed 42; 50 epochs; training batch size 8; num_workers 0; validation every epoch.
- Original Sen1Floods11 training/validation CSVs; no test or Bolivia CSVs.
- S1+S2, all 15 channels; training-dataset z-score normalisation; 120-pixel training crops.
- Cross-entropy, ignore index 255, no class weights; AdamW, weight decay 0.01; unchanged default betas and epsilon.
- Cosine annealing with five warmup epochs, start factor 0.1 and eta_min 0.
- Validation sliding windows: tile size 120, stride 80, tile batch size 8, evaluation batch size 1.
- Checkpoint selection: validation mIoU exclusively (`checkpoint_metric: miou`).

The existing factory passes `model.encoder_weights: imagenet` to `segmentation_models_pytorch.Unet`. Source inspection of the installed library confirms that it loads encoder weights before adapting the input convolution. For 15 channels it repeats the three pretrained RGB kernels and scales them by 3/15. The decoder/head are initialised separately. This does not change the dataset normalisation or band selection.

The optimiser includes all parameters with requires_grad=True. Existing runtime checks require all baseline parameters to remain trainable and the optimiser to include every trainable parameter. Inspect `runtime_setup.json` for `baseline_all_parameters_trainable` and `optimizer_matches_trainable_parameters`, both true. Runtime metadata now distinguishes a pretrained encoder/random decoder and records `encoder_weights`.

This preparation used source/configuration inspection only: no model was instantiated, no weights downloaded and no training or evaluation executed. The first run may download ImageNet encoder weights if they are not cached. Actual loading and runtime checks occur when you launch it. Matching configurations does not imply bitwise reproduction of historical runs across code, dependency or hardware changes.

## Run the five trials sequentially

```powershell
Set-Location D:\UNI\GeoTest
& "D:\UNI\ANCILLARY WORK\.venv\Scripts\python.exe" -u run_batch.py
```

Each invocation creates a new timestamp/UUID subdirectory under:

```text
runs/sen1floods11/baselines/resnet18_unet_imagenet/tuning/s1s2/
  lr<LR>_e50_warmup5_seed42/<timestamp_uuid>/
    config.yaml
    runtime_setup.json
    summary.json
    checkpoints/best.pt
    metrics/history.json
```

Previous scratch configurations and outputs are untouched. Use `run_batch.py` for this sweep. Its CONFIGS list contains the five ImageNet trials; it stops on the first failure. Previous evaluation YAMLs remain available unchanged.

## Compare completed trials

After all trials finish, rank the completed runs using only saved validation checkpoint scores:

```powershell
Set-Location D:\UNI\GeoTest
Get-ChildItem 'runs/sen1floods11/baselines/resnet18_unet_imagenet/tuning/s1s2' -Recurse -Filter summary.json |
    ForEach-Object {
        $s = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
        if ($s.training.epochs_completed -eq 50 -and
            $s.best_checkpoint.selection_split -eq 'val' -and
            $s.best_checkpoint.selection_metric -eq 'miou' -and
            $null -ne $s.best_checkpoint.selection_value) {
            [PSCustomObject]@{
                Experiment = $s.experiment.name
                Epoch = $s.best_checkpoint.epoch
                Validation_mIoU_percent = 100 * $s.best_checkpoint.selection_value
                Run = $_.DirectoryName
            }
        }
    } | Sort-Object Validation_mIoU_percent -Descending | Format-Table -AutoSize
```

Select the LR with the highest unrounded validation mIoU among the five completed trials. Do not use test/Bolivia scores. Check successful process completion as well as the summaries. Repeated launches create additional runs; identify the intended five trials rather than choosing a favourable rerun. Exact ties remain ties; no new tie-breaking hyperparameter is introduced.
