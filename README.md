# YOLOv11-rs

Build dependency setup and the audited lockfile are described in [DEPENDENCY_SECURITY.md](DEPENDENCY_SECURITY.md).

YOLOv11 object detection implemented in Rust using the [Candle](https://github.com/huggingface/candle) ML framework. Supports both training and inference. Can be used as a library or as a CLI.

Based on the PyTorch re-implementation in [YOLOv11-pt](https://github.com/jahongir7174/YOLOv11-pt).

* 2026-09-26: Work on improving training etc
* 2026-08-23: Update to latest Burn. Currently linked my own fork; will fix once PRs accepted
* 2026-07-03: File-by-file audit done. Seems promising but need to update my CUDA and do deeper testing

## This is an LLM-mediated faithful translation, not the original code

* You can [see how we approach translations here](https://github.com/henriksson-lab/rustification)
* In short, we mostly agree with [this manifesto](https://rewrites.bio/)
* **Check the original GitHub pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug
  reports to the original developers**. Use the Rust translation GitHub issues page instead.
* If this is scientific code and you use it for your research:
  * Please cite the original authors
  * Behavior is not guaranteed to be the same as the original version. Be sure to specify the git commit hash of the Rust translation
  * If you like our translations, feel free to also cite [our preprint](https://doi.org/10.48550/arXiv.2608.13029)

## License

License derives from PyTorch reimplementation. It is likely AGPL 3.0

## Requirements

- Rust 1.70+
- (Optional) CUDA toolkit for GPU acceleration

## Building

```bash
# CPU only
cargo build --release

# With CUDA support
cargo build --release --features cuda
```

## Library Usage

Add to your `Cargo.toml`:

```toml
[dependencies]
yolov11 = { git = "https://github.com/henriksson-lab/YOLOv11-rs" }
candle-core = "0.8"
candle-nn = "0.8"
```

### Inference with pretrained weights

```rust
use candle_core::{DType, Device, Tensor};
use candle_nn::VarMap;
use yolov11::model::model::yolo_v11_n;
use yolov11::model::nms;

fn main() -> anyhow::Result<()> {
    let device = Device::Cpu;
    let num_classes = 80;

    // Load model with safetensors weights
    let mut varmap = VarMap::new();
    let vb = candle_nn::VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = yolo_v11_n(num_classes, &device, vb)?;
    varmap.load("weights/best.safetensors")?;

    // Prepare input: [1, 3, 640, 640] normalized to 0..1
    let image = Tensor::zeros((1, 3, 640, 640), DType::F32, &device)?;

    // Run inference
    let output = model.forward_infer(&image)?; // [1, 84, 8400]

    // Apply NMS
    let detections = nms::batch_nms(&output, 0.25, 0.45, 300)?;
    for det in &detections[0] {
        println!(
            "class={} conf={:.2} box=({:.0},{:.0},{:.0},{:.0})",
            det.class, det.confidence, det.x1, det.y1, det.x2, det.y2
        );
    }

    Ok(())
}
```

### Loading PyTorch .pt weights

```rust
use candle_core::{DType, Device};
use yolov11::model::model::yolo_v11_n;

fn main() -> anyhow::Result<()> {
    let device = Device::Cpu;

    // VarBuilder::from_pth loads the .pt state dict directly
    let vb = candle_nn::VarBuilder::from_pth("weights/best.pt", DType::F32, &device)?;
    let model = yolo_v11_n(80, &device, vb)?;

    // model is ready for inference
    Ok(())
}
```

### Loading and preprocessing an image

```rust
use candle_core::Device;
use yolov11::data::resize::{letterbox, image_to_tensor};

fn main() -> anyhow::Result<()> {
    let device = Device::Cpu;
    let img = image::open("photo.jpg")?;

    // Resize to 640x640 with letterboxing
    let (resized, _ratio, _pad) = letterbox(&img, 640, false)?;

    // Convert to tensor [3, 640, 640] in 0..1 range
    let tensor = image_to_tensor(&resized, &device)?;

    // Add batch dimension: [1, 3, 640, 640]
    let input = tensor.unsqueeze(0)?;

    Ok(())
}
```

### Using a different model variant

```rust
use candle_core::{DType, Device};
use candle_nn::VarMap;
use yolov11::model::model::{yolo_v11_s, yolo_v11_m, yolo_v11_x};

fn main() -> anyhow::Result<()> {
    let device = Device::Cpu;
    let varmap = VarMap::new();
    let vb = candle_nn::VarBuilder::from_varmap(&varmap, DType::F32, &device);

    // Available: yolo_v11_n, yolo_v11_t, yolo_v11_s, yolo_v11_m, yolo_v11_l, yolo_v11_x
    let model = yolo_v11_s(80, &device, vb)?;

    Ok(())
}
```

### End-to-end: load image, run inference, get detections

```rust
use candle_core::{DType, Device};
use candle_nn::VarMap;
use yolov11::data::resize::{letterbox, image_to_tensor};
use yolov11::model::model::yolo_v11_n;
use yolov11::model::nms;

fn detect(image_path: &str, weights_path: &str) -> anyhow::Result<Vec<nms::Detection>> {
    let device = Device::Cpu;

    // Load model
    let mut varmap = VarMap::new();
    let vb = candle_nn::VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = yolo_v11_n(80, &device, vb)?;
    varmap.load(weights_path)?;

    // Preprocess
    let img = image::open(image_path)?;
    let (resized, _ratio, _pad) = letterbox(&img, 640, false)?;
    let input = image_to_tensor(&resized, &device)?.unsqueeze(0)?;

    // Inference + NMS
    let output = model.forward_infer(&input)?;
    let mut detections = nms::batch_nms(&output, 0.25, 0.45, 300)?;

    Ok(detections.remove(0))
}
```

## CLI Usage

### Training

```bash
cargo run --release -- train \
    --config default_args.yaml \
    --data-dir /path/to/COCO
```

### Evaluation

Original benchmark baseline: evaluation is against the local `YOLOv11-pt/`
PyTorch reference (`v0.0.1-4-ge4987b3-dirty`, commit `e4987b35a1bd`) on
public COCO `val2017` with local weights. The official image archive is
`http://images.cocodataset.org/zips/val2017.zip`; annotations/YOLO labels
are expected in the COCO-format directory described below.

Latest captured benchmark attempt: 2026-07-14, Rust commit `447caf2`. The
Python reference completed full `Dataset/COCO/val2017.txt` evaluation over
5,000 images at 7.49 ms/image internally (45.46 s wall by `/usr/bin/time`,
1,995,072 KiB max RSS). The Rust/Candle CUDA run failed before inference on
this host because `/usr/lib/x86_64-linux-gnu/libcuda.so.570.133.20` lacks
`cuCoredumpDeregisterCompleteCallback` required by `cudarc 0.19.4`; a CUDA
13.2 stub-library retry failed with `CUDA_ERROR_STUB_LIBRARY`. A symbol probe of
`/usr/lib/x86_64-linux-gnu/libcuda.so.570.133.20` showed `cuInit`,
`cuDriverGetVersion`, and the coredump get/set symbols, but not
`cuCoredumpDeregisterCompleteCallback`, so this needs a compatible NVIDIA driver
runtime rather than a different local dataset path. Raw rows are tracked in
`benchmarks/YOLOv11-rs.tsv` in the presentation repository.

```bash
cargo run --release -- test \
    --config default_args.yaml \
    --data-dir /path/to/COCO \
    --weights weights/best.safetensors
```

### Loading PyTorch weights

```bash
cargo run --release -- test \
    --config default_args.yaml \
    --data-dir /path/to/COCO \
    --weights path/to/best.pt
```

Or convert to safetensors first (requires Python with `torch` and `safetensors`):

```bash
python convert_weights.py path/to/best.pt -o weights/best.safetensors
```

### CLI Reference

```
yolov11 <COMMAND>

Commands:
  train  Train the model
  test   Evaluate the model
```

**train options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--config` | (required) | Path to config YAML (see `default_args.yaml`) |
| `--data-dir` | (required) | Path to dataset root (COCO format) |
| `--input-size` | 640 | Input image size |
| `--batch-size` | 32 | Training batch size |
| `--epochs` | 600 | Number of training epochs |
| `--weights` | | Resume from weights file (`.safetensors` or `.pt`) |

**test options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--config` | (required) | Path to config YAML (see `default_args.yaml`) |
| `--data-dir` | (required) | Path to dataset root (COCO format) |
| `--input-size` | 640 | Input image size |
| `--weights` | | Path to weights file (`.safetensors` or `.pt`) |

## Dataset Structure

Expects COCO-format layout with YOLO-format label files:

```
COCO/
    train2017.txt          # list of image filenames
    val2017.txt
    images/
        train2017/
            000001.jpg
            ...
        val2017/
            000001.jpg
            ...
    labels/
        train2017/
            000001.txt     # class cx cy w h (normalized)
            ...
        val2017/
            000001.txt
            ...
```

## Model Variants

| Variant | Constructor |
|---------|-------------|
| Nano | `yolo_v11_n` |
| Tiny | `yolo_v11_t` |
| Small | `yolo_v11_s` |
| Medium | `yolo_v11_m` |
| Large | `yolo_v11_l` |
| XLarge | `yolo_v11_x` |

## Project Structure

```
src/
    model/     Model architecture, loss, NMS, metrics
    data/      Dataset loading, augmentations, image preprocessing
    train/     Training loop, evaluation, EMA, LR scheduling
    main.rs    CLI with train/test subcommands
    lib.rs     Library entry point
```

## Training Details

- SGD optimizer with linear warmup and linear decay
- Gradient accumulation (effective batch size 64)
- Exponential moving average (EMA) of model weights
- Mosaic augmentation (disabled for last 10 epochs)
- HSV jitter, random perspective, flips
- Checkpoints saved in safetensors format

## Reference

- [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- [jahongir7174/YOLOv11-pt](https://github.com/jahongir7174/YOLOv11-pt)
