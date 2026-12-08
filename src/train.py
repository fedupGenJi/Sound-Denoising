import argparse
from pathlib import Path
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.dataset import VoiceBankDemandDataset
from src.model import CompactNonCausalCRNUNet


def apply_crm_complex(
    noisy_stft: torch.Tensor,
    pred_crm: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
    length: int,
) -> torch.Tensor:
    """
    Args:
        noisy_stft: [B, 2, F, T] (real, imag)
        pred_crm:   [B, 2, F, T] (crm_real, crm_imag)
    Returns:
        est_wav: [B, length]
    """
    xr, xi = noisy_stft[:, 0], noisy_stft[:, 1]
    mr, mi = pred_crm[:, 0], pred_crm[:, 1]

    est_r = xr * mr - xi * mi
    est_i = xr * mi + xi * mr
    est_spec = torch.complex(est_r, est_i)

    return torch.istft(
        est_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        length=length,
    )


def compute_loss(
    pred_crm: torch.Tensor,
    target_crm: torch.Tensor,
    noisy_stft: torch.Tensor,
    clean_wav: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
    wav_weight: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    crm_loss = F.l1_loss(pred_crm, target_crm)
    est_wav = apply_crm_complex(
        noisy_stft=noisy_stft,
        pred_crm=pred_crm,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        length=clean_wav.shape[-1],
    )
    wav_loss = F.l1_loss(est_wav, clean_wav)
    total_loss = crm_loss + wav_weight * wav_loss
    return total_loss, crm_loss, wav_loss


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
    wav_weight: float,
    sample_out_dir: Path | None = None,
) -> tuple[float, float]:
    model.eval()
    total_losses, wav_losses = [], []

    for batch_idx, batch in enumerate(loader):
        feat_in = batch["feat_in"].to(device, non_blocking=True)
        crm_target = batch["crm_target"].to(device, non_blocking=True)
        clean_wav = batch["clean_wav"].to(device, non_blocking=True)

        pred_crm = model(feat_in)
        loss, _, wav_loss = compute_loss(
            pred_crm=pred_crm,
            target_crm=crm_target,
            noisy_stft=feat_in,
            clean_wav=clean_wav,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            wav_weight=wav_weight,
        )
        total_losses.append(loss.item())
        wav_losses.append(wav_loss.item())

        if sample_out_dir is not None and batch_idx == 0:
            sample_out_dir.mkdir(parents=True, exist_ok=True)
            est_wav = apply_crm_complex(
                noisy_stft=feat_in,
                pred_crm=pred_crm,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                length=clean_wav.shape[-1],
            )
            uid = batch["utt_id"][0]
            sf.write(
                sample_out_dir / f"{uid}_denoised.wav",
                est_wav[0].cpu().numpy(),
                16000,
            )

    mean_total = sum(total_losses) / max(len(total_losses), 1)
    mean_wav = sum(wav_losses) / max(len(wav_losses), 1)
    return mean_total, mean_wav


def parse_args():
    parser = argparse.ArgumentParser(description="Train Compact Non-Causal CRN-UNet (CRM)")
    parser.add_argument("--train-manifest", type=Path, default=Path("data/manifests/train_ids.txt"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/manifests/test_ids.txt"))
    parser.add_argument("--train-clean-dir", type=Path, default=Path("data_16k/train/clean"))
    parser.add_argument("--train-noisy-dir", type=Path, default=Path("data_16k/train/noisy"))
    parser.add_argument("--val-clean-dir", type=Path, default=Path("data_16k/test/clean"))
    parser.add_argument("--val-noisy-dir", type=Path, default=Path("data_16k/test/noisy"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--sample-dir", type=Path, default=Path("outputs/samples"))

    parser.add_argument("--segment-samples", type=int, default=32000)  # 2.0s @ 16kHz
    parser.add_argument("--n-fft", type=int, default=512)
    parser.add_argument("--hop-length", type=int, default=128)
    parser.add_argument("--clamp-bound", type=float, default=10.0)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--rnn-hidden", type=int, default=64)
    parser.add_argument("--wav-weight", type=float, default=10.0)

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window = torch.hann_window(args.n_fft, device=device)

    train_ds = VoiceBankDemandDataset(
        manifest_path=args.train_manifest,
        clean_dir=args.train_clean_dir,
        noisy_dir=args.train_noisy_dir,
        is_train=True,
        segment_samples=args.segment_samples,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        clamp_bound=args.clamp_bound,
    )
    val_ds = VoiceBankDemandDataset(
        manifest_path=args.val_manifest,
        clean_dir=args.val_clean_dir,
        noisy_dir=args.val_noisy_dir,
        is_train=False,
        segment_samples=args.segment_samples,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        clamp_bound=args.clamp_bound,
    )

    if args.max_train_samples is not None:
        train_ds = Subset(train_ds, range(min(args.max_train_samples, len(train_ds))))
    if args.max_val_samples is not None:
        val_ds = Subset(val_ds, range(min(args.max_val_samples, len(val_ds))))

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    model = CompactNonCausalCRNUNet(
        base_channels=args.base_channels,
        rnn_hidden=args.rnn_hidden,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    print(f"Training on {device} | train samples: {len(train_ds)} | val samples: {len(val_ds)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            feat_in = batch["feat_in"].to(device, non_blocking=True)
            crm_target = batch["crm_target"].to(device, non_blocking=True)
            clean_wav = batch["clean_wav"].to(device, non_blocking=True)

            optimizer.zero_grad()
            pred_crm = model(feat_in)
            loss, _, _ = compute_loss(
                pred_crm=pred_crm,
                target_crm=crm_target,
                noisy_stft=feat_in,
                clean_wav=clean_wav,
                n_fft=args.n_fft,
                hop_length=args.hop_length,
                window=window,
                wav_weight=args.wav_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)
        val_loss, val_wav_l1 = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            n_fft=args.n_fft,
            hop_length=args.hop_length,
            window=window,
            wav_weight=args.wav_weight,
            sample_out_dir=args.sample_dir / f"epoch_{epoch:02d}",
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Wav L1: {val_wav_l1:.4f}"
        )

        torch.save(model.state_dict(), args.checkpoint_dir / "last.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.checkpoint_dir / "best.pt")


if __name__ == "__main__":
    main()