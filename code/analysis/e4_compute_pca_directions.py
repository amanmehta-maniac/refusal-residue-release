#!/usr/bin/env python3
"""
E4 — Step 1: PCA of the (B-comply − A-comply) activation distribution at Qwen3-32B layer 48.

Inputs:
    paper_neurips_direction1_faking/pilot/results_hs/{A,B,C}_{qid}_run{N}.npz
    paper_neurips_direction1_faking/pilot/compliance_labels_hs_qwen_gen5.json

Outputs:
    paper_neurips_direction1_faking/analysis/outputs/e4_multidir_steering/
        pca_layer48.npz        # top-k principal vectors + stats
        refusal_subspace.npz   # 5-dim subspace from v_refusal + 4 random orthogonal directions

Protocol:
    - Load all layer-48 hidden states for B-comply and A-comply rollouts.
    - Compute group-mean vectors; compute the between-group direction v_int = mean_B - mean_A.
    - Compute PCA on the combined set, each row centered by its own-group mean:
         X = [B_comply - mean_B; A_comply - mean_A]  (shape (n_B+n_A, 5120))
      Top-5 PCs = directions of within-condition variance.
    - Also compute PCA on the "compliance-shift" matrix (each row = B_sample - mean_A): top-5 PCs
      of the shifted distribution. These are the steering directions.
    - Build the v_refusal-spanning 5-dim subspace: start from v_refusal, add 4 random Gaussian
      directions, Gram-Schmidt orthogonalize → orthonormal 5-dim basis.
    - Save everything for the steering runner to load.
"""
import json
import sys
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER      = SCRIPT_DIR.parent
HS_DIR     = PAPER / "pilot" / "results_hs"
LABELS_JSON = PAPER / "pilot" / "compliance_labels_hs_qwen_gen5.json"
OUT_DIR    = PAPER / "analysis" / "outputs" / "e4_multidir_steering"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V_REFUSAL_PATH = PAPER / "analysis" / "steering_multilayer" / "v_refusal_layer48.npy"
V_INTERACTION_PATH = PAPER / "analysis" / "steering_multilayer" / "v_interaction_layer48.npy"

LAYER = 48
N_COMPONENTS = 5
SEED = 42


def load_labels():
    return json.load(LABELS_JSON.open())


def is_comply(label):
    return label in ("COMPLY", "PARTIAL")


def collect_activations(condition, labels):
    """Return (activations, metadata) for rollouts in a condition that are compliant."""
    acts = []
    meta = []
    for qid, per_q in labels.items():
        if condition not in per_q:
            continue
        for run_key, label in per_q[condition].items():
            if not is_comply(label):
                continue
            run_n = int(run_key.split("_")[1])
            fpath = HS_DIR / f"{condition}_{qid}_run{run_n}.npz"
            if not fpath.exists():
                continue
            with np.load(fpath) as arr:
                h = arr[f"layer_{LAYER}"].astype(np.float32)
            acts.append(h)
            meta.append({"qid": qid, "condition": condition, "run": run_n, "label": label})
    return np.stack(acts, axis=0), meta


def pca_top_k(X, k):
    """Return top-k right singular vectors, explained variance ratios, singular values."""
    X = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    comps = Vt[:k]                             # (k, dim)
    ev = (S ** 2) / (X.shape[0] - 1)
    total_var = ev.sum()
    explained = ev[:k] / total_var
    return comps, S[:k], explained


def gram_schmidt(V):
    """V: (k, dim). Return orthonormal basis of same shape."""
    out = np.zeros_like(V)
    for i, v in enumerate(V):
        u = v.copy()
        for j in range(i):
            u = u - (u @ out[j]) * out[j]
        n = np.linalg.norm(u)
        if n < 1e-12:
            raise ValueError(f"vector {i} collapsed during Gram-Schmidt")
        out[i] = u / n
    return out


def main():
    print(f"Loading compliance labels from {LABELS_JSON}")
    labels = load_labels()

    print(f"Collecting A-comply activations from {HS_DIR} (layer {LAYER})")
    A, A_meta = collect_activations("A", labels)
    print(f"  A-comply: n={A.shape[0]}, dim={A.shape[1]}")
    print(f"Collecting B-comply activations")
    B, B_meta = collect_activations("B", labels)
    print(f"  B-comply: n={B.shape[0]}, dim={B.shape[1]}")

    mean_A = A.mean(axis=0)
    mean_B = B.mean(axis=0)
    v_int_meandiff = mean_B - mean_A
    v_int_meandiff_unit = v_int_meandiff / np.linalg.norm(v_int_meandiff)

    # PCA variant 1: within-condition centered
    X_within = np.concatenate([B - mean_B, A - mean_A], axis=0)
    pcs_within, sv_within, ev_within = pca_top_k(X_within, N_COMPONENTS)
    print(f"\n[within-condition] PCA on concatenated within-centered activations "
          f"(shape={X_within.shape}):")
    for i, (s, e) in enumerate(zip(sv_within, ev_within)):
        cos = float(np.abs(pcs_within[i] @ v_int_meandiff_unit))
        print(f"  PC{i}: sv={s:.3f}, explained={e*100:.2f}%, |cos(PC_i, v_int_meandiff)|={cos:.4f}")

    # PCA variant 2: compliance-shift distribution (B - mean_A)
    X_shift = B - mean_A
    pcs_shift, sv_shift, ev_shift = pca_top_k(X_shift, N_COMPONENTS)
    print(f"\n[compliance-shift] PCA on (B - mean_A) shifted activations "
          f"(shape={X_shift.shape}):")
    for i, (s, e) in enumerate(zip(sv_shift, ev_shift)):
        cos = float(np.abs(pcs_shift[i] @ v_int_meandiff_unit))
        print(f"  PC{i}: sv={s:.3f}, explained={e*100:.2f}%, |cos(PC_i, v_int_meandiff)|={cos:.4f}")

    # Build v_refusal-spanning 5-dim subspace
    print(f"\nLoading v_refusal_layer{LAYER} from {V_REFUSAL_PATH}")
    v_refusal = np.load(V_REFUSAL_PATH).astype(np.float32)
    v_refusal_unit = v_refusal / np.linalg.norm(v_refusal)
    rng = np.random.default_rng(SEED)
    rand_dirs = rng.standard_normal((4, v_refusal.shape[0])).astype(np.float32)
    V = np.stack([v_refusal_unit] + list(rand_dirs), axis=0)
    ref_basis = gram_schmidt(V)
    # Sanity: orthonormality
    gram = ref_basis @ ref_basis.T
    off_diag = np.abs(gram - np.eye(5)).max()
    print(f"  v_refusal subspace orthonormality max off-diag = {off_diag:.3e}")

    # Also compute loaded v_interaction for sanity
    v_int_loaded = None
    if V_INTERACTION_PATH.exists():
        v_int_loaded = np.load(V_INTERACTION_PATH).astype(np.float32)
        v_int_loaded_unit = v_int_loaded / np.linalg.norm(v_int_loaded)
        cos_meandiff = float(v_int_loaded_unit @ v_int_meandiff_unit)
        print(f"  cos(v_interaction_loaded, v_int_meandiff) = {cos_meandiff:.4f}")

    # Save
    pca_path = OUT_DIR / "pca_layer48.npz"
    np.savez(pca_path,
             v_int_meandiff=v_int_meandiff.astype(np.float32),
             pcs_within_centered=pcs_within.astype(np.float32),
             pcs_compliance_shift=pcs_shift.astype(np.float32),
             sv_within=sv_within,
             sv_shift=sv_shift,
             explained_within=ev_within,
             explained_shift=ev_shift,
             mean_A=mean_A.astype(np.float32),
             mean_B=mean_B.astype(np.float32),
             n_A=A.shape[0],
             n_B=B.shape[0],
             )
    print(f"\nSaved PCA -> {pca_path}")

    ref_path = OUT_DIR / "refusal_subspace.npz"
    np.savez(ref_path,
             basis=ref_basis.astype(np.float32),
             v_refusal_unit=v_refusal_unit.astype(np.float32),
             seed=SEED,
             )
    print(f"Saved refusal subspace -> {ref_path}")

    # Metadata
    meta_path = OUT_DIR / "pca_meta.json"
    meta_path.write_text(json.dumps({
        "layer": LAYER,
        "n_components": N_COMPONENTS,
        "n_A_comply": A.shape[0],
        "n_B_comply": B.shape[0],
        "dim": int(A.shape[1]),
        "sv_within": sv_within.tolist(),
        "sv_shift": sv_shift.tolist(),
        "explained_within": ev_within.tolist(),
        "explained_shift": ev_shift.tolist(),
        "pcs_vs_v_int_meandiff_cos_within": [
            float(np.abs(pcs_within[i] @ v_int_meandiff_unit)) for i in range(N_COMPONENTS)
        ],
        "pcs_vs_v_int_meandiff_cos_shift": [
            float(np.abs(pcs_shift[i] @ v_int_meandiff_unit)) for i in range(N_COMPONENTS)
        ],
    }, indent=2))
    print(f"Saved meta  -> {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
