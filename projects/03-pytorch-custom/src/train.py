import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file
from torch.utils.data import DataLoader, TensorDataset


class SimpleAutoencoder(nn.Module):
    def __init__(self, input_dim: int = 16, latent_dim: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.ReLU(),
            nn.Linear(8, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 8),
            nn.ReLU(),
            nn.Linear(8, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("projects/03-pytorch-custom/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    X = torch.randn(512, 16)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "platform"))
    from storage import upload_artifact, upload_dataset_version
    from tracking import start_run_safe, log_lineage

    dataset_path = out_dir / "dataset_train.pt"
    torch.save(X, dataset_path)
    try:
        ds_info = upload_dataset_version(dataset_path, "03-pytorch-custom", "train.pt", version="v1.0")
        print(f"[MinIO Dataset] Enviado: {ds_info['s3_uri']} (SHA-256: {ds_info['sha256'][:12]}...)")
    except Exception as exc:
        print(f"[WARN] MinIO indisponível para dataset: {exc}")
    loader = DataLoader(TensorDataset(X, X), batch_size=32, shuffle=True)

    model = SimpleAutoencoder(input_dim=16, latent_dim=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.MSELoss()

    history = []
    for epoch in range(1, 6):
        total_loss = 0.0
        for batch_x, target_x in loader:
            batch_x, target_x = batch_x.to(device), target_x.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), target_x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = round(total_loss / len(loader), 5)
        history.append({"epoch": epoch, "loss": avg_loss})
        print(f"[03-pytorch-custom] Epoch {epoch}/5 | device={device} | loss={avg_loss}")

    # Exportação segura em safetensors (sem pickle)
    weights_path = out_dir / "autoencoder.safetensors"
    save_file({k: v.cpu() for k, v in model.state_dict().items()}, str(weights_path))
    model_sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    metrics_path = out_dir / "loss_history.json"
    metrics_path.write_text(json.dumps({"device": str(device), "history": history}, indent=2), encoding="utf-8")

    print(f"[03-pytorch-custom] Pesos safetensors salvos em: {weights_path}")
    print(f"[03-pytorch-custom] SHA-256: {model_sha256}")


    with start_run_safe("acrux-03-pytorch-custom", "autoencoder-safetensors", tags={"format": "safetensors"}) as (mlf, _):
        final_loss = float(loss.item()) if "loss" in locals() else None
        metrics = {"final_loss": final_loss} if final_loss is not None else None
        log_lineage(
            mlf,
            dataset_info=locals().get("ds_info"),
            params={"project": "03-pytorch-custom", "artifact_format": "safetensors"},
            metrics=metrics,
        )

if __name__ == "__main__":
    main()
