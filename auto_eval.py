"""Auto-evaluation loop: watches checkpoints/ for new best.pt files and evaluates them."""
import torch, json, time, sys
from pathlib import Path
from data import get_dataloaders
from models import NBeats, Informer, SCINet
from norms import wrap_with_norm
from train import Trainer

CKPT = Path("checkpoints")
RESULTS_PATH = Path("paper_output/current_results.json")
INPUT_LENS = {
    "ETTh1": {24: 48, 48: 96, 168: 168, 336: 336, 720: 360, 960: 336},
    "ETTh2": {24: 48, 48: 96, 168: 168, 336: 336, 720: 360, 960: 336},
    "ETTm1": {24: 48, 48: 96, 96: 192, 288: 288, 672: 336, 1344: 336},
}


def load_results():
    return json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}


def save_results(r):
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(r, indent=2))


def eval_new():
    results = load_results()
    new_count = 0
    for cp in sorted(CKPT.glob("*/best.pt")):
        tag = cp.parent.name
        if tag in results:
            continue
        parts = tag.split("_")
        try:
            ds   = parts[0]
            mn   = parts[-4]
            norm = parts[-3]
            pl   = int(parts[-2])
            il   = INPUT_LENS.get(ds, {}).get(pl, pl)
            K    = 7
            if mn == "nbeats":
                base = NBeats(il, pl, K)
            elif mn == "informer":
                base = Informer(il, pl, K, d_model=64, n_heads=2, n_enc_layers=2,
                                n_dec_layers=1, d_ff=128, factor=5, dropout=0.05,
                                token_len=min(48, il // 2))
            elif mn == "scinet":
                base = SCINet(il, pl, K, n_levels=3, hidden_size=1, kernel_size=5, dropout=0.5)
            else:
                continue
            model = wrap_with_norm(base, norm, K)
            model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
            loaders = get_dataloaders(ds, il, pl, "./data", batch_size=64)
            trainer = Trainer(model, loaders, device="cpu", checkpoint_dir=cp.parent)
            r = trainer.evaluate("test", load_best=False)
            results[tag] = r
            save_results(results)
            print(f"EVAL {tag}: MSE={r['mse']:.4f} MAE={r['mae']:.4f}", flush=True)
            new_count += 1
        except Exception as e:
            print(f"SKIP {tag}: {e}", flush=True)
    return new_count, len(results)


once = "--once" in sys.argv
while True:
    n, total = eval_new()
    print(f"[{time.strftime('%H:%M:%S')}] total={total} new={n}", flush=True)
    if once:
        break
    time.sleep(45)
