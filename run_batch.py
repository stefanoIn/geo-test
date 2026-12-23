import subprocess
import sys
from pathlib import Path

# ImageNet-pretrained ResNet-18 LR tuning; seed 42, validation mIoU selection.
CONFIGS = [
    "configs/resnet_unet/resnet18_imagenet_tuning/s1s2_lr0.0001.yaml",
    "configs/resnet_unet/resnet18_imagenet_tuning/s1s2_lr0.0003.yaml",
    "configs/resnet_unet/resnet18_imagenet_tuning/s1s2_lr0.001.yaml",
    "configs/resnet_unet/resnet18_imagenet_tuning/s1s2_lr0.003.yaml",
    "configs/resnet_unet/resnet18_imagenet_tuning/s1s2_lr0.005.yaml",
]

if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    for config in CONFIGS:
        if not (project_dir / config).is_file():
            raise FileNotFoundError(config)

    for index, config in enumerate(CONFIGS, start=1):
        print(f"\n[{index}/{len(CONFIGS)}] Starting {config}", flush=True)
        result = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-u", "run.py", "--path", config],
            cwd=project_dir,
        )
        if result.returncode != 0:
            raise SystemExit(
                f"Failed: {config}; exit code {result.returncode} "
                f"(0x{result.returncode & 0xFFFFFFFF:08X}). Remaining trials were not started."
            )
        print(f"Completed {config}", flush=True)
