# Optional Models (GroundingDINO / SAM 2 / HQ-SAM / DINOv2)

This project works without heavy models. If you want higher-quality masks, install these **optional** stacks in conda env `vnc`.

## GroundingDINO (text-guided boxes)

```bash
conda activate vnc
pip install --upgrade pip
pip install git+https://github.com/IDEA-Research/GroundingDINO.git
```

## SAM 2 (best mask refinement)

```bash
conda activate vnc
pip install --upgrade pip
pip install git+https://github.com/facebookresearch/sam2.git
```

## HQ-SAM (fine ornament edges)

```bash
conda activate vnc
pip install --upgrade pip
pip install git+https://github.com/SysCV/sam-hq.git
```

## DINOv2 (feature extraction for texture discovery)

```bash
conda activate vnc
pip install --upgrade pip
pip install git+https://github.com/facebookresearch/dinov2.git
```

## Notes

- Some repos require CUDA-compatible PyTorch. Install a matching `torch` build first.
- If installs fail due to build dependencies, use the official repo instructions for your platform.
