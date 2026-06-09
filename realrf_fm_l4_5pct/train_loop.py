from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from .config import save_config
from .data import LabelEncoder, RFManifestDataset, collate_batch
from .gpu import configure_torch_performance, copy_with_batch_size, cuda_memory_report, tune_batch_size
from .manifest import read_manifest, validate_manifest
from .metrics import MetricsWriter, classification_outputs, environment_report, make_run_dir, write_classification_files
from .model import RealRFClassifier, RealRFFM
from .reproducibility import seed_everything, sha256_path, sha256_text, source_snapshot


def run_training(config: dict) -> Path:
    import torch

    seed_everything(int(config.get("seed", 2026)))
    configure_torch_performance()
    config = dict(config)
    config["training"] = dict(config["training"])
    config["training"]["precision"] = _resolve_precision(config["training"].get("precision", "32-true"))
    run_dir = make_run_dir(config["metrics"]["output_dir"], config["run_name"])
    writer = MetricsWriter(
        run_dir,
        tensorboard=bool(config["metrics"].get("tensorboard", True)),
        wandb_mode=config["metrics"].get("wandb", "auto"),
    )
    save_config(config, run_dir / "config.resolved.yaml")
    (run_dir / "config_hash.json").write_text(
        json.dumps({"sha256": sha256_text(json.dumps(config, sort_keys=True, default=str))}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (run_dir / "environment_report.json").write_text(json.dumps(environment_report(), indent=2, sort_keys=True), encoding="utf-8")
    (run_dir / "source_snapshot.json").write_text(json.dumps(source_snapshot(), indent=2, sort_keys=True), encoding="utf-8")

    manifest_path = Path(config["data"]["manifest_path"])
    shutil.copy2(manifest_path, run_dir / "manifest.csv")
    (run_dir / "manifest_hash.json").write_text(
        json.dumps({"path": str(manifest_path), "sha256": sha256_path(manifest_path)}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    records = read_manifest(manifest_path)
    required_splits = _split_set(config["data"].get("require_splits", []))
    errors, counts = validate_manifest(
        records,
        strict_measured_only=bool(config["data"].get("strict_measured_only", True)),
        check_hashes=False,
        required_splits=required_splits,
    )
    (run_dir / "manifest_validation.json").write_text(
        json.dumps({"valid": not errors, "errors": errors, "counts": counts}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if errors:
        raise ValueError("Manifest failed validation before training: " + "; ".join(errors[:10]))
    signal_length = int(config["data"]["signal_length"])
    task = config["training"]["task"]

    train_records = [record for record in records if record.split == "train"]
    val_records = [record for record in records if record.split == "val"]
    test_records = [record for record in records if record.split == "test"]
    if not train_records:
        raise ValueError("Manifest has no train split records")
    if not val_records:
        val_records = test_records or train_records

    label_classes = sorted(set(record.label for record in records))
    label_encoder = LabelEncoder(label_classes)
    normalization = str(config["data"].get("normalization", "none"))
    train_ds = RFManifestDataset(train_records, signal_length, label_encoder=label_encoder, normalization=normalization)
    val_ds = RFManifestDataset(val_records, signal_length, label_encoder=label_encoder, normalization=normalization)
    test_ds = RFManifestDataset(test_records or val_records, signal_length, label_encoder=label_encoder, normalization=normalization)
    model_factory = lambda: _build_backbone(config, signal_length)
    if config["training"].get("auto_batch_size", False):
        sample_iq = train_ds[0]["iq"].unsqueeze(0)
        probed_batch_size = tune_batch_size(config, model_factory, signal_length, sample_iq=sample_iq)
        physical_batch_size = min(probed_batch_size, max(1, len(train_records)))
        config = copy_with_batch_size(config, physical_batch_size)
        steps_per_epoch = max(1, (len(train_records) + physical_batch_size - 1) // physical_batch_size)
        if physical_batch_size < probed_batch_size and steps_per_epoch > 1:
            config["training"]["accumulate_grad_batches"] = max(
                int(config["training"].get("accumulate_grad_batches", 1)),
                min(steps_per_epoch, (probed_batch_size + physical_batch_size - 1) // physical_batch_size),
            )
        desired_effective = int(config["training"].get("desired_effective_batch_size") or probed_batch_size)
        if desired_effective > physical_batch_size:
            config["training"]["accumulate_grad_batches"] = max(
                int(config["training"].get("accumulate_grad_batches", 1)),
                (desired_effective + physical_batch_size - 1) // physical_batch_size,
            )
        writer.log(
            {
                "event": "auto_batch_size",
                "probed_batch_size": probed_batch_size,
                "physical_batch_size": physical_batch_size,
                "desired_effective_batch_size": desired_effective,
                "accumulate_grad_batches": config["training"].get("accumulate_grad_batches", 1),
            }
        )
        save_config(config, run_dir / "config.resolved.yaml")
        (run_dir / "config_hash.json").write_text(
            json.dumps({"sha256": sha256_text(json.dumps(config, sort_keys=True, default=str))}, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    train_loader = _loader(train_ds, config, shuffle=True)
    val_loader = _loader(val_ds, config, shuffle=False)
    test_loader = _loader(test_ds, config, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = config["training"]["precision"]
    backbone = model_factory()
    pretrained_checkpoint = config["training"].get("pretrained_checkpoint")
    if pretrained_checkpoint:
        resolved_checkpoint = _resolve_checkpoint_path(pretrained_checkpoint, config)
        _load_pretrained_backbone(backbone, str(resolved_checkpoint), writer)
    if task == "classification":
        model = RealRFClassifier(backbone, num_classes=len(label_classes))
        if config["training"].get("freeze_backbone", False):
            for parameter in model.backbone.parameters():
                parameter.requires_grad = False
    else:
        model = backbone
    if config["training"].get("compile", False):
        try:
            model = torch.compile(model)
        except Exception as exc:
            writer.log({"event": "compile_fallback", "error": str(exc)})

    optimizer = _adamw(model.parameters(), config)
    fabric = _make_fabric(config, device)
    if fabric:
        fabric.launch()
        model, optimizer = fabric.setup(model, optimizer)
        train_loader, val_loader, test_loader = fabric.setup_dataloaders(train_loader, val_loader, test_loader)
        device = fabric.device
        scaler = None
        writer.log({"event": "fabric_enabled", "precision": precision, "device": str(device)})
    else:
        model = model.to(device)
        scaler = torch.cuda.amp.GradScaler(enabled=("16" in precision and "bf16" not in precision and device.type == "cuda"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    max_steps = config["training"].get("max_steps")
    accumulate = max(1, int(config["training"].get("accumulate_grad_batches", 1)))
    global_step = 0
    train_samples = 0
    train_started = time.perf_counter()

    for epoch in range(int(config["training"]["epochs"])):
        model.train()
        current_accumulation = accumulate
        for batch_idx, batch in enumerate(train_loader):
            global_step += 1
            zero_grad = batch_idx % accumulate == 0
            if zero_grad:
                current_accumulation = min(accumulate, len(train_loader) - batch_idx)
            optimizer_step = ((batch_idx + 1) % accumulate == 0) or ((batch_idx + 1) == len(train_loader))
            metrics = _step(
                model,
                batch,
                device,
                precision,
                task,
                optimizer,
                scaler,
                train=True,
                grad_clip=config["training"].get("gradient_clip_val", 0.0),
                fabric=fabric,
                zero_grad=zero_grad,
                optimizer_step=optimizer_step,
                loss_scale=current_accumulation,
            )
            train_samples += int(batch["iq"].shape[0])
            metrics.update({"epoch": epoch, "step": global_step, "split": "train"})
            writer.log(metrics)
            if max_steps and global_step >= int(max_steps):
                break
        val_metrics = evaluate(model, val_loader, device, precision, task, label_classes, fabric=fabric)
        val_metrics.update({"epoch": epoch, "step": global_step, "split": "val"})
        writer.log(val_metrics)
        torch.save({"model_state_dict": model.state_dict(), "config": config, "classes": label_classes}, run_dir / "last_checkpoint.pt")
        if max_steps and global_step >= int(max_steps):
            break

    test_metrics = evaluate(model, test_loader, device, precision, task, label_classes, run_dir=run_dir, fabric=fabric)
    test_metrics.update({"step": global_step, "split": "test"})
    writer.log(test_metrics)
    if task != "classification":
        write_classification_files(
            run_dir,
            {"not_applicable": True, "reason": f"classification outputs are not defined for task={task}"},
            [],
            [],
        )
    elapsed = max(time.perf_counter() - train_started, 1e-9)
    gpu_profile = cuda_memory_report()
    gpu_profile.update(
        {
            "actual_batch_size": int(config["training"]["batch_size"]),
            "effective_batch_size": int(config["training"]["batch_size"]) * accumulate,
            "accumulate_grad_batches": accumulate,
            "precision": precision,
            "train_samples": train_samples,
            "train_seconds": elapsed,
            "throughput_samples_per_second": train_samples / elapsed,
        }
    )
    (run_dir / "gpu_profile.json").write_text(json.dumps(gpu_profile, indent=2, sort_keys=True), encoding="utf-8")
    writer.summary(
        {
            "run_dir": str(run_dir),
            "task": task,
            "test": test_metrics,
            "batch_size": config["training"]["batch_size"],
            "effective_batch_size": int(config["training"]["batch_size"]) * accumulate,
        }
    )
    writer.close()
    return run_dir


def evaluate(model, loader, device, precision: str, task: str, classes: list[str], run_dir: Path | None = None, fabric=None) -> dict:
    import torch

    model.eval()
    total_loss = 0.0
    total = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for batch in loader:
            metrics = _step(model, batch, device, precision, task, None, None, train=False, fabric=fabric)
            batch_size = batch["iq"].shape[0]
            total_loss += metrics["loss"] * batch_size
            total += batch_size
            if task == "classification":
                y_true.extend(metrics["y_true"])
                y_pred.extend(metrics["y_pred"])
    result = {"loss": total_loss / max(1, total)}
    if task == "classification":
        report, confusion = classification_outputs(y_true, y_pred, classes)
        result.update({"accuracy": report["accuracy"], "macro_f1": report["macro_f1"]})
        if run_dir:
            write_classification_files(run_dir, report, confusion, classes)
    return result


def _step(
    model,
    batch,
    device,
    precision,
    task,
    optimizer,
    scaler,
    train: bool,
    grad_clip: float = 0.0,
    fabric=None,
    zero_grad: bool = True,
    optimizer_step: bool = True,
    loss_scale: int = 1,
) -> dict:
    import torch
    import torch.nn.functional as F

    iq = batch["iq"].to(device, non_blocking=True)
    labels = batch["label"].to(device, non_blocking=True)
    if train and zero_grad:
        optimizer.zero_grad(set_to_none=True)
    autocast_context = fabric.autocast() if fabric else _autocast(device, precision)
    with autocast_context:
        if task == "classification":
            logits = model(iq)
            loss = F.cross_entropy(logits, labels)
        else:
            output = model(iq)
            loss = output.loss
    if train:
        scaled_loss = loss / max(1, loss_scale)
        if fabric:
            fabric.backward(scaled_loss)
            if optimizer_step:
                if grad_clip:
                    fabric.clip_gradients(model, optimizer, max_norm=grad_clip)
                optimizer.step()
        elif scaler and scaler.is_enabled():
            scaler.scale(scaled_loss).backward()
            if optimizer_step:
                if grad_clip:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
        else:
            scaled_loss.backward()
            if optimizer_step:
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
    metrics = {"loss": float(loss.detach().cpu())}
    if task == "classification":
        pred = torch.argmax(logits.detach(), dim=1)
        metrics["accuracy"] = float((pred == labels).float().mean().cpu())
        metrics["y_true"] = labels.detach().cpu().tolist()
        metrics["y_pred"] = pred.cpu().tolist()
    else:
        metrics["raw_recon_loss"] = float(output.raw_recon_loss.detach().cpu())
        metrics["spec_recon_loss"] = float(output.spec_recon_loss.detach().cpu())
        metrics["contrastive_loss"] = float(output.contrastive_loss.detach().cpu())
        metrics["next_window_loss"] = float(output.next_window_loss.detach().cpu())
    return metrics


def _build_backbone(config: dict, signal_length: int) -> RealRFFM:
    model_cfg = config["model"]
    return RealRFFM(
        signal_length=signal_length,
        embed_dim=int(model_cfg["embed_dim"]),
        raw_patch_size=int(model_cfg["raw_patch_size"]),
        depth=int(model_cfg["depth"]),
        num_heads=int(model_cfg["num_heads"]),
        dropout=float(model_cfg["dropout"]),
        mask_ratio=float(model_cfg["mask_ratio"]),
        spec_n_fft=int(model_cfg["spec_n_fft"]),
        spec_hop_length=int(model_cfg["spec_hop_length"]),
        spec_patch=tuple(model_cfg["spec_patch"]),
        projection_dim=int(model_cfg["projection_dim"]),
        denoise_std=float(model_cfg.get("denoise_std", 0.01)),
        contrastive_weight=float(model_cfg.get("contrastive_weight", 0.2)),
        next_window_prediction=bool(model_cfg.get("next_window_prediction", False)),
        next_window_weight=float(model_cfg.get("next_window_weight", 0.1)),
    )


def _split_set(value) -> set[str] | None:
    if not value:
        return None
    if isinstance(value, str):
        return {item.strip() for item in value.split(",") if item.strip()} or None
    return {str(item).strip() for item in value if str(item).strip()} or None


def _loader(dataset, config: dict, shuffle: bool):
    from torch.utils.data import DataLoader
    batch_size = min(int(config["training"]["batch_size"]), max(1, len(dataset)))
    num_workers = int(config["data"].get("num_workers", 0))
    kwargs = {}
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(config["data"].get("persistent_workers", True))
        kwargs["prefetch_factor"] = int(config["data"].get("prefetch_factor", 2))

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=bool(config["data"].get("pin_memory", True)),
        collate_fn=collate_batch,
        drop_last=shuffle and config["training"]["task"] == "pretrain" and len(dataset) >= batch_size * 2,
        **kwargs,
    )


def _adamw(parameters, config: dict):
    import torch

    trainable_parameters = [parameter for parameter in parameters if parameter.requires_grad]
    kwargs = {
        "lr": float(config["training"]["lr"]),
        "weight_decay": float(config["training"]["weight_decay"]),
    }
    try:
        return torch.optim.AdamW(trainable_parameters, fused=True, **kwargs)
    except TypeError:
        return torch.optim.AdamW(trainable_parameters, **kwargs)


def _load_pretrained_backbone(backbone: RealRFFM, checkpoint_path: str, writer: MetricsWriter) -> None:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    cleaned = {}
    for key, value in state.items():
        normalized = key
        for prefix in ("_orig_mod.", "module.", "backbone."):
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix):]
        if normalized.startswith("head."):
            continue
        cleaned[normalized] = value
    missing, unexpected = backbone.load_state_dict(cleaned, strict=False)
    writer.log(
        {
            "event": "pretrained_backbone_loaded",
            "checkpoint": checkpoint_path,
            "missing_keys": len(missing),
            "unexpected_keys": len(unexpected),
        }
    )


def _resolve_checkpoint_path(value: str, config: dict) -> Path:
    if str(value).lower() != "auto":
        path = Path(value)
        if not path.exists():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {path}")
        return path
    base = Path(config["metrics"]["output_dir"])
    candidates = sorted(
        list(base.glob("realrf_fm_l4_5pct*/last_checkpoint.pt"))
        + list(base.glob("*pretrain*/last_checkpoint.pt")),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            "pretrained_checkpoint is 'auto', but no pretraining checkpoint was found under runs/. "
            "Run configs/lightning_l4_5pct_pretrain.yaml first, or set training.pretrained_checkpoint explicitly."
        )
    return candidates[0]


def _make_fabric(config: dict, device):
    mode = str(config["training"].get("fabric", "auto")).lower()
    if mode in {"false", "0", "no", "off"}:
        return None
    try:
        from lightning.fabric import Fabric
    except Exception:
        if mode in {"true", "1", "yes", "on"}:
            raise
        return None
    accelerator = "cuda" if device.type == "cuda" else "cpu"
    return Fabric(accelerator=accelerator, devices=1, precision=config["training"]["precision"])


def _autocast(device, precision: str):
    import contextlib
    import torch

    if device.type != "cuda" or precision in {"32", "32-true"}:
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if "bf16" in precision else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _resolve_precision(requested: str) -> str:
    import torch

    precision = str(requested)
    if "bf16" in precision and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        return "16-mixed"
    return precision
