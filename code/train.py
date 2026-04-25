"""
train.py
========
Tek bir VARYANT için iki-aşamalı (Persuade → Kaggle-Only) DeBERTa V3 Large
eğitimini 5-fold CV ile yürütür.

Kullanım:
  python train.py --variant v1_mse_cls_1024 --stage 1 --fold 0
  python train.py --variant v1_mse_cls_1024 --stage 2 --fold 0
  python train.py --variant v1_mse_cls_1024 --stage 1 --all-folds
  python train.py --variant v1_mse_cls_1024 --stage 2 --all-folds --pseudo

--pseudo verildiğinde Stage-1 Persuade verisi `data/persuade_pseudo.csv`
dosyasından (pseudo-label + gerçek label karışımı) alınır.
"""

from __future__ import annotations
import argparse, gc, json, logging, math, os, random, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# --experiment CLI arg'ını import'tan önce env'e koy ki config.py doğru
# EXPERIMENT değerini okusun (EXPERIMENT env path'leri belirliyor).
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--experiment", default=None)
_pre_args, _ = _pre.parse_known_args()
if _pre_args.experiment is not None:
    os.environ["EXPERIMENT"] = _pre_args.experiment

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from dataset import EssayDataset, Collator
from model import (
    EssayScorer, regression_loss, ordinal_loss,
    ordinal_logits_to_score, get_llrd_parameter_groups,
)
from metrics import qwk, apply_thresholds, optimise_thresholds_single


# ──────────────────────────────────────────────────────────────────────
# Util
# ──────────────────────────────────────────────────────────────────────
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_variant(name: str):
    for v in C.VARIANTS:
        if v.name == name:
            return v
    raise ValueError(f"Variant not found: {name}")


def setup_logging(variant: str, stage: int, fold: int) -> logging.Logger:
    log_file = C.LOG_DIR / f"{variant}_stage{stage}_fold{fold}.log"
    handlers = [logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger(variant)


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(C.ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
        return out or None
    except Exception:
        return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_run_meta(v, stage: int, fold: int, use_pseudo: bool,
                    n_train: int, n_valid: int,
                    require_stage1: bool, stage1_ckpt_found: bool) -> dict:
    return {
        "variant": v.name,
        "stage": stage,
        "fold": fold,
        "experiment": os.environ.get("EXPERIMENT", C.EXPERIMENT),
        "use_pseudo": bool(use_pseudo),
        "require_stage1": bool(require_stage1),
        "stage1_ckpt_found": bool(stage1_ckpt_found),
        "n_train": int(n_train),
        "n_valid": int(n_valid),
        "started_at_utc": _now_iso(),
        "hparams": {
            "backbone": C.BACKBONE,
            "max_len": v.max_len,
            "pooling": v.pooling,
            "loss": v.loss,
            "lr_stage1": v.lr_stage1,
            "lr_stage2": v.lr_stage2,
            "epochs_stage1": v.epochs_stage1,
            "epochs_stage2": v.epochs_stage2,
            "batch_train": C.BATCH_TRAIN,
            "batch_eval": C.BATCH_EVAL,
            "grad_accum": C.GRAD_ACCUM,
            "warmup_ratio": C.WARMUP_RATIO,
            "weight_decay": C.WEIGHT_DECAY,
            "layerwise_lr_decay": C.LAYERWISE_LR_DECAY,
            "dropout": C.DROPOUT,
            "precision": C.PRECISION,
            "use_torch_compile": C.USE_TORCH_COMPILE,
            "num_folds": C.NUM_FOLDS,
            "seed_base": v.seed,
            "seed_effective": v.seed + fold,
        },
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_name": (torch.cuda.get_device_name(0)
                            if torch.cuda.is_available() else "cpu"),
            "bf16_supported": (torch.cuda.is_bf16_supported()
                               if torch.cuda.is_available() else False),
            "git_commit": _git_commit(),
            "cwd": str(C.ROOT),
        },
    }


# ──────────────────────────────────────────────────────────────────────
# Veri yükleme
# ──────────────────────────────────────────────────────────────────────
def load_stage_data(stage: int, fold: int, use_pseudo: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage / fold için train ve valid DataFrame döndürür."""
    labeled = pd.read_csv(C.LABELED_TRAIN_CSV)
    if stage == 1:
        # Persuade 2.0 üstünde pre-train
        df_train_all = labeled[labeled["kaynak"] == "persuade"].copy()
        # Eğer pseudo-label dosyası varsa ve istenmişse override et
        pseudo_path = C.DATA_DIR / "persuade_pseudo.csv"
        if use_pseudo and pseudo_path.exists():
            pseudo = pd.read_csv(pseudo_path)
            df_train_all = df_train_all.merge(
                pseudo[["essay_id", "pseudo_score"]], on="essay_id", how="left"
            )
            m = df_train_all["pseudo_score"].notna()
            # Pseudo-label'ı gerçek skorun yerine koy (FLG yaklaşımı)
            df_train_all.loc[m, "score"] = df_train_all.loc[m, "pseudo_score"]
            df_train_all.drop(columns=["pseudo_score"], inplace=True)
    elif stage == 2:
        # Kaggle-Only üstünde fine-tune
        df_train_all = labeled[labeled["kaynak"] == "kaggle_only"].copy()
    else:
        raise ValueError(stage)

    # Valid fold: tüm train'den (persuade+kaggle_only) gelen fold==fold kayıtları
    df_valid = labeled[labeled["fold"] == fold].copy()
    # Stage-1 ve Stage-2 train setlerinden valid fold'u *dışla* (leak önleme)
    df_train = df_train_all[df_train_all["fold"] != fold].copy()

    return df_train, df_valid


# ──────────────────────────────────────────────────────────────────────
# Eğitim döngüsü
# ──────────────────────────────────────────────────────────────────────
def train_one_fold(variant_name: str, stage: int, fold: int, use_pseudo: bool,
                   require_stage1: bool = False):
    v = get_variant(variant_name)
    log = setup_logging(variant_name, stage, fold)
    set_seed(v.seed + fold)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("=" * 72)
    log.info("Device            : %s", device)
    log.info("Experiment        : %s", os.environ.get("EXPERIMENT", C.EXPERIMENT))
    log.info("Variant / Stage / Fold : %s  /  Stage-%d  /  Fold-%d",
             v.name, stage, fold)
    log.info("use_pseudo        : %s", use_pseudo)
    log.info("require_stage1    : %s", require_stage1)
    log.info("Backbone          : %s", C.BACKBONE)
    log.info("max_len / pooling : %d / %s", v.max_len, v.pooling)
    log.info("loss              : %s", v.loss)
    log.info("lr (stage1/stage2): %.2e / %.2e", v.lr_stage1, v.lr_stage2)
    log.info("epochs (st1/st2)  : %d / %d", v.epochs_stage1, v.epochs_stage2)
    log.info("batch (tr/eval)   : %d / %d  (grad_accum=%d)",
             C.BATCH_TRAIN, C.BATCH_EVAL, C.GRAD_ACCUM)
    log.info("precision / seed  : %s / %d", C.PRECISION, v.seed + fold)
    log.info("Git commit        : %s", _git_commit())
    log.info("=" * 72)

    df_tr, df_va = load_stage_data(stage, fold, use_pseudo)
    log.info("train %d  valid %d", len(df_tr), len(df_va))

    tokenizer = AutoTokenizer.from_pretrained(C.BACKBONE)

    label_type = "ordinal" if v.loss == "ordinal" else "regression"
    ds_tr = EssayDataset(df_tr, tokenizer, v.max_len, label_type=label_type)
    ds_va = EssayDataset(df_va, tokenizer, v.max_len, label_type=label_type)

    coll = Collator(tokenizer)
    dl_tr = DataLoader(
        ds_tr, batch_size=C.BATCH_TRAIN, shuffle=True,
        num_workers=4, pin_memory=True, collate_fn=coll, drop_last=True,
    )
    dl_va = DataLoader(
        ds_va, batch_size=C.BATCH_EVAL, shuffle=False,
        num_workers=4, pin_memory=True, collate_fn=coll,
    )

    # Stage-2'de Stage-1 checkpoint'inden başla
    head_type = "ordinal" if v.loss == "ordinal" else "regression"
    model = EssayScorer(
        backbone=C.BACKBONE, pooling=v.pooling, head_type=head_type,
        dropout=C.DROPOUT,
    )
    stage1_ckpt_found = False
    if stage == 2:
        s1 = C.ckpt_path(v.name, fold, 1) / "pytorch_model.bin"
        if s1.exists():
            log.info("Stage-1 checkpoint yükleniyor: %s", s1)
            sd = torch.load(s1, map_location="cpu")
            model.load_state_dict(sd, strict=False)
            stage1_ckpt_found = True
        else:
            msg = (f"Stage-1 checkpoint bulunamadı: {s1}. "
                   "Stage-2 eğitiminin baseline DeBERTa'dan başlaması, "
                   "E1/E2 deneylerini geçersiz kılar (gerçekte E0 olur).")
            if require_stage1:
                log.error(msg)
                raise SystemExit(
                    "Stage-1 checkpoint yok ve --require-stage1 bayrağı verildi. "
                    "Önce `python train.py --stage 1 --all-folds` koşun ya da "
                    "doğru --experiment değerini geçin."
                )
            log.warning("%s Baseline DeBERTa ile başlıyor (E0-benzeri davranış).", msg)
    model.to(device)

    # run_meta.json (checkpoint klasörüne yazılır; stage-özel)
    ckpt_dir_for_meta = C.ckpt_path(v.name, fold, stage)
    ckpt_dir_for_meta.mkdir(parents=True, exist_ok=True)
    run_meta = _build_run_meta(
        v, stage, fold, use_pseudo, len(df_tr), len(df_va),
        require_stage1=require_stage1,
        stage1_ckpt_found=stage1_ckpt_found,
    )
    (ckpt_dir_for_meta / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    log.info("run_meta yazıldı: %s", ckpt_dir_for_meta / "run_meta.json")

    if C.USE_TORCH_COMPILE:
        model = torch.compile(model)  # PyTorch 2.x ARM wheel

    # Optimizer
    base_lr = v.lr_stage1 if stage == 1 else v.lr_stage2
    epochs  = v.epochs_stage1 if stage == 1 else v.epochs_stage2
    param_groups = get_llrd_parameter_groups(
        model if not hasattr(model, "_orig_mod") else model._orig_mod,
        base_lr=base_lr,
    )
    optimizer = AdamW(param_groups, lr=base_lr, weight_decay=C.WEIGHT_DECAY)

    total_steps = math.ceil(len(dl_tr) / C.GRAD_ACCUM) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * C.WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    # AMP
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[C.PRECISION]
    scaler = torch.cuda.amp.GradScaler(enabled=(C.PRECISION == "fp16"))

    best_qwk = -1.0
    ckpt_dir = C.ckpt_path(v.name, fold, stage)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    per_epoch_qwk = []
    t_fold_start = time.time()

    for ep in range(epochs):
        model.train()
        t0 = time.time()
        running = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(dl_tr):
            batch = {k: val.to(device, non_blocking=True) for k, val in batch.items()}
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=(C.PRECISION != "fp32")):
                out = model(batch["input_ids"], batch["attention_mask"])
                if v.loss == "ordinal":
                    loss = ordinal_loss(out, batch["labels"])
                else:
                    loss = regression_loss(out, batch["labels"], kind=v.loss)
            loss = loss / C.GRAD_ACCUM

            if C.PRECISION == "fp16":
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running += loss.item() * C.GRAD_ACCUM

            if (step + 1) % C.GRAD_ACCUM == 0:
                if C.PRECISION == "fp16":
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 50 == 0:
                log.info("ep=%d step=%d loss=%.4f lr=%.2e",
                         ep, step, running / (step + 1), scheduler.get_last_lr()[0])

        val_qwk, val_cont = evaluate(model, dl_va, v, device, dtype)
        log.info("[ep %d] train_loss=%.4f  val_QWK=%.4f  elapsed=%.1fs",
                 ep, running / max(1, len(dl_tr)), val_qwk, time.time() - t0)
        per_epoch_qwk.append({"epoch": ep, "val_qwk": float(val_qwk),
                              "train_loss": float(running / max(1, len(dl_tr))),
                              "epoch_seconds": float(time.time() - t0)})

        if val_qwk > best_qwk:
            best_qwk = val_qwk
            # Checkpoint kaydet
            to_save = model._orig_mod if hasattr(model, "_orig_mod") else model
            torch.save(to_save.state_dict(), ckpt_dir / "pytorch_model.bin")
            np.save(ckpt_dir / "val_cont.npy", val_cont)
            (ckpt_dir / "meta.json").write_text(json.dumps({
                "variant": v.name, "stage": stage, "fold": fold,
                "epoch": ep, "val_qwk": best_qwk,
            }, indent=2))
            log.info("  → Yeni best, checkpoint kaydedildi.")

    log.info("Fold %d tamamlandı. Best QWK = %.4f", fold, best_qwk)

    # run_meta'ya bitiş bilgisi ekle
    run_meta["finished_at_utc"] = _now_iso()
    run_meta["total_seconds"] = float(time.time() - t_fold_start)
    run_meta["per_epoch"] = per_epoch_qwk
    run_meta["final_best_val_qwk"] = float(best_qwk)
    (ckpt_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return best_qwk


@torch.no_grad()
def evaluate(model, loader, v, device, dtype):
    model.eval()
    preds = []
    scores = []
    for batch in loader:
        batch = {k: val.to(device, non_blocking=True) for k, val in batch.items()}
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(C.PRECISION != "fp32")):
            out = model(batch["input_ids"], batch["attention_mask"])
        if v.loss == "ordinal":
            cont = ordinal_logits_to_score(out).float().cpu().numpy()
        else:
            cont = out.float().cpu().numpy()
        preds.append(cont)
        scores.append(batch["score_int"].cpu().numpy())
    cont = np.concatenate(preds)
    y = np.concatenate(scores)
    # Eğitim sırasında threshold'u hızlı (bootstrap=5) ile tahmin et
    t = optimise_thresholds_single(y, cont, n_bootstrap=5)
    yhat = apply_thresholds(cont, t)
    return qwk(y, yhat), cont


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--stage",   type=int, required=True, choices=[1, 2])
    ap.add_argument("--fold",    type=int, default=None)
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--pseudo", action="store_true",
                    help="Stage-1 Persuade verisini pseudo-label ile değiştir.")
    ap.add_argument("--require-stage1", action="store_true",
                    help="Stage-2 eğitiminde Stage-1 checkpoint zorunlu; "
                         "yoksa hata vererek dur. Sessiz E0-fallback'i engeller.")
    ap.add_argument("--experiment", default=os.environ.get("EXPERIMENT", "E2"),
                    help="Ablation deney etiketi (E0|E1|E2|E3|E1p…). "
                         "Checkpoint ve OOF'lar bu etikete göre ayrı klasörde.")
    args = ap.parse_args()

    folds = list(range(C.NUM_FOLDS)) if args.all_folds else [args.fold]
    if args.fold is None and not args.all_folds:
        raise SystemExit("--fold N ya da --all-folds gerekli")

    for f in folds:
        print(f"\n================  {args.variant} stage={args.stage} fold={f}  ================")
        train_one_fold(args.variant, args.stage, f,
                       use_pseudo=args.pseudo,
                       require_stage1=args.require_stage1)


if __name__ == "__main__":
    main()
