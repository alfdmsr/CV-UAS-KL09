#!/usr/bin/env python3
"""
Final Project P04 — Visual Inspection & Object Measurement (Kubus Busa/Kayu)
Pipeline:
  1. Deteksi koin referensi (Rp 200, diameter 25.00 mm) untuk kalibrasi mm/piksel
  2. Segmentasi kubus: Metode 1 (Otsu Grayscale) vs Metode 2 (Otsu HSV Saturation)
  3. Operasi morfologi (Opening & Closing) untuk pembersihan mask
  4. Pengukuran panjang & lebar dengan cv2.minAreaRect (tahan rotasi)
  5. Koreksi paralaks geometris opsional + klasifikasi OK/NG
  6. Evaluasi kuantitatif (MAE, Error Relatif, Precision, Recall, F1, Confusion Matrix)
  7. Visualisasi hasil anotasi dan grafik eksperimen
"""

import argparse
import glob
import os
import re
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Fase 3: Segmentasi & Morfologi
# ---------------------------------------------------------------------------
def seg_otsu(img):
    """Metode 1: Otsu thresholding pada citra grayscale."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return m


def seg_hsv(img):
    """Metode 2: Otsu thresholding pada channel Saturation (HSV)."""
    s = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    s = cv2.GaussianBlur(s, (5, 5), 0)
    _, m = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m


def clean_mask(m, k=5):
    """Pembersihan noise kecil (opening) dan lubang kecil (closing)."""
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)


# ---------------------------------------------------------------------------
# Fase 4: Kalibrasi Koin & Pengukuran Kubus
# ---------------------------------------------------------------------------
def crop_stand_margin(img, keep_ratio=0.82):
    """Memotong tepi bawah jika ujung penyangga HP masuk frame."""
    h = img.shape[0]
    return img[: int(h * keep_ratio), :]


def find_coin(img, coin_mm=25.0):
    """
    Mendeteksi koin referensi untuk kalibrasi skala mm/piksel.
    Mengutamakan cv2.HoughCircles (tahan terhadap pantulan logam & bayangan),
    dengan fallback ke metode kontur Otsu circularity > 0.85.
    """
    m_hsv = clean_mask(seg_hsv(img))
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 9), 2)

    # 1. Deteksi lingkaran berbasis HoughCircles (tidak di dalam mask kubus)
    for p1, p2 in [(80, 35), (50, 28), (40, 22)]:
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=100,
            param1=p1,
            param2=p2,
            minRadius=45,
            maxRadius=95,
        )
        if circles is not None:
            for (x, y, r) in np.round(circles[0, :]).astype(int):
                if 0 <= y < img.shape[0] and 0 <= x < img.shape[1]:
                    if m_hsv[y, x] == 0:
                        return coin_mm / (2.0 * float(r)), (int(x), int(y), int(r))

    # 2. Fallback: Otsu grayscale circularity > 0.85
    m_otsu = clean_mask(seg_otsu(img))
    cnts, _ = cv2.findContours(m_otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        a, p = cv2.contourArea(c), cv2.arcLength(c, True)
        if a < 500 or p == 0:
            continue
        circ = 4 * np.pi * a / (p ** 2)
        if circ > 0.85:
            (cx, cy), r = cv2.minEnclosingCircle(c)
            return coin_mm / (2.0 * float(r)), (int(cx), int(cy), int(r))

    return None, None


def measure_cube(mask, mm_per_px, parallax_scale=1.0):
    """Mengukur panjang & lebar permukaan atas kubus dengan minAreaRect."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_a = None, 0
    for c in cnts:
        a, p = cv2.contourArea(c), cv2.arcLength(c, True)
        if p == 0 or a < 500:
            continue
        if 4 * np.pi * a / (p ** 2) > 0.85:
            continue  # lewati koin bulat
        if a > best_a:
            best, best_a = c, a

    if best is None:
        return None

    rect = cv2.minAreaRect(best)
    (w, h) = rect[1]
    L_raw = max(w, h) * mm_per_px
    W_raw = min(w, h) * mm_per_px
    L_corr = L_raw * parallax_scale
    W_corr = W_raw * parallax_scale
    return L_corr, W_corr, L_raw, W_raw, best, rect


def parse_filename(filename):
    """Ekstrak cube_id dan kategori dari nama file, misal K01_normal_01.jpg."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    m = re.match(r"^([A-Za-z]\d+)_([A-Za-z]+)_(\d+)$", stem)
    if m:
        return m.group(1).upper(), m.group(2).lower()
    return stem, "unknown"


def annotate_image(img, coin_info, measure_res, status_pred, metode):
    """Menggambar kotak berotasi, lingkaran koin, ukuran mm, dan label OK/NG."""
    vis = img.copy()
    if coin_info is not None:
        cx, cy, r = coin_info
        cv2.circle(vis, (cx, cy), r, (0, 200, 0), 3)
        cv2.putText(
            vis,
            f"Koin (d={2*r}px)",
            (max(10, cx - r), max(25, cy - r - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 180, 0),
            2,
        )

    if measure_res is not None:
        L_corr, W_corr, _, _, _, rect = measure_res
        box = np.int32(cv2.boxPoints(rect))
        color = (0, 200, 0) if status_pred == "OK" else (0, 0, 230)
        cv2.drawContours(vis, [box], 0, color, 3)

        header = f"[{metode.upper()}] L={L_corr:.2f}mm W={W_corr:.2f}mm | {status_pred}"
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 42), (25, 25, 25), -1)
        cv2.putText(vis, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
    else:
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 42), (25, 25, 25), -1)
        cv2.putText(
            vis,
            f"[{metode.upper()}] GAGAL DETEKSI",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 0, 255),
            2,
        )
    return vis


# ---------------------------------------------------------------------------
# Fase 5 & 7: Evaluasi & Visualisasi
# ---------------------------------------------------------------------------
def compute_classification_metrics(df_m):
    """Menghitung TP, FP, FN, TN, Precision, Recall, F1 secara manual (NumPy)."""
    valid = df_m[df_m["status_pred"].isin(["OK", "NG"]) & df_m["status_gt"].isin(["OK", "NG"])]
    tp = int(((valid["status_pred"] == "OK") & (valid["status_gt"] == "OK")).sum())
    fp = int(((valid["status_pred"] == "OK") & (valid["status_gt"] == "NG")).sum())
    fn = int(((valid["status_pred"] == "NG") & (valid["status_gt"] == "OK")).sum())
    tn = int(((valid["status_pred"] == "NG") & (valid["status_gt"] == "NG")).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / len(valid) if len(valid) > 0 else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "n_valid": len(valid),
    }


def generate_plots(df, raw_dir, out_img_dir):
    """Menghasilkan seluruh grafik eksperimen wajib (Fase 6 & 7)."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Grafik batang MAE per metode dan per kategori pencahayaan
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    cats = ["normal", "redup", "bayangan", "rotasi"]
    cats_present = [c for c in cats if c in df["kategori"].unique()]
    x = np.arange(len(cats_present))
    width = 0.35

    otsu_mae = [df[(df["metode"] == "otsu") & (df["kategori"] == c)]["abs_err_mm"].mean() for c in cats_present]
    hsv_mae = [df[(df["metode"] == "hsv") & (df["kategori"] == c)]["abs_err_mm"].mean() for c in cats_present]

    b1 = ax.bar(x - width / 2, otsu_mae, width, label="Otsu Grayscale", color="#D95F02")
    b2 = ax.bar(x + width / 2, hsv_mae, width, label="Otsu HSV (Saturation)", color="#1B9E77")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                            ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("MAE Panjang (mm)")
    ax.set_title("Perbandingan MAE Pengukuran: Otsu Grayscale vs HSV Saturation")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in cats_present])
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_img_dir, "mae_by_method_lighting.png"), dpi=160)
    plt.close()

    # 2. Scatter Prediksi vs Ground Truth (Jangka Sorong) dengan garis y = x
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, met, col, title in [
        (axes[0], "hsv", "#1B9E77", "HSV Saturation (Terkoreksi Paralaks)"),
        (axes[1], "otsu", "#D95F02", "Otsu Grayscale (Terkoreksi Paralaks)"),
    ]:
        sub = df[df["metode"] == met].dropna(subset=["length_pred", "length_gt"])
        for grp, marker, c in [("baru", "o", col), ("lama", "^", "#377EB8")]:
            g = sub[sub["group"] == grp]
            ax.scatter(g["length_gt"], g["length_pred"], label=f"Kubus {grp}", alpha=0.8, s=55, marker=marker, color=c)
        lo = min(23.5, sub["length_gt"].min() - 0.5)
        hi = max(27.0, min(60.0, sub["length_pred"].max() + 1.0)) if len(sub) else 27.0
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Garis ideal (y = x)")
        ax.set_xlabel("Ground Truth Jangka Sorong (mm)")
        ax.set_ylabel("Prediksi Sistem (mm)")
        ax.set_title(title)
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_img_dir, "scatter_pred_vs_gt.png"), dpi=160)
    plt.close()

    # 3. Confusion Matrix OK/NG (Otsu vs HSV)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
    for ax, met, title in [(axes[0], "hsv", "Confusion Matrix — HSV"), (axes[1], "otsu", "Confusion Matrix — Otsu")]:
        m = compute_classification_metrics(df[df["metode"] == met])
        cm = np.array([[m["TP"], m["FN"]], [m["FP"], m["TN"]]])
        ax.grid(False)
        im = ax.imshow(cm, cmap="Blues", vmin=0)
        thresh = cm.max() * 0.6
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] >= thresh else "black", fontsize=13, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred OK", "Pred NG"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Aktual OK", "Aktual NG"])
        ax.set_title(f"{title}\n(F1={m['f1']:.2f}, Acc={m['accuracy']:.2f})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_img_dir, "confusion_matrix.png"), dpi=160)
    plt.close()

    # 4. Perbandingan Mask Otsu vs HSV berdampingan untuk 4 kategori
    fig, axes = plt.subplots(4, 3, figsize=(9.5, 11.5))
    sample_files = [
        ("Normal", "L01_normal_01.jpg"),
        ("Redup", "L01_redup_01.jpg"),
        ("Bayangan", "K01_bayangan_01.jpg"),
        ("Rotasi", "K01_rotasi_01.jpg"),
    ]
    for row_i, (label, fn) in enumerate(sample_files):
        p = os.path.join(raw_dir, fn)
        if not os.path.exists(p):
            continue
        img = crop_stand_margin(cv2.imread(p))
        mo = clean_mask(seg_otsu(img))
        mh = clean_mask(seg_hsv(img))
        axes[row_i, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[row_i, 0].set_title(f"{label} — Asli ({fn})", fontsize=9)
        axes[row_i, 1].imshow(mo, cmap="gray")
        axes[row_i, 1].set_title("Mask Otsu Grayscale", fontsize=9)
        axes[row_i, 2].imshow(mh, cmap="gray")
        axes[row_i, 2].set_title("Mask HSV Saturation", fontsize=9)
        for c in range(3):
            axes[row_i, c].axis("off")
    plt.suptitle("Perbandingan Kualitas Mask: Otsu Grayscale vs HSV Saturation", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_img_dir, "mask_comparison.png"), dpi=150)
    plt.close()

    # 5. Visualisasi 2 Kasus Gagal Utama
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.5))
    fail_cases = [
        ("Kasus Gagal 1: Bayangan Membelah Frame (Otsu Menelan Latar)", "K01_bayangan_01.jpg"),
        ("Kasus Gagal 2: Koin & Kubus Terlalu Dekat (Kontur Melebur)", "K01_rotasi_01.jpg"),
    ]
    for r_i, (desc, fn) in enumerate(fail_cases):
        p = os.path.join(raw_dir, fn)
        if not os.path.exists(p):
            continue
        img = crop_stand_margin(cv2.imread(p))
        mo = clean_mask(seg_otsu(img))
        axes[r_i, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[r_i, 0].set_title(f"{desc}\n(Citra Asli)", fontsize=9)
        axes[r_i, 1].imshow(mo, cmap="gray")
        axes[r_i, 1].set_title("Hasil Mask Otsu Grayscale (Gagal)", fontsize=9)
        axes[r_i, 0].axis("off")
        axes[r_i, 1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_img_dir, "failure_cases.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Pipeline P04: Pengukuran Kubus dengan OpenCV")
    parser.add_argument("--input", default="dataset/raw", help="Folder citra input")
    parser.add_argument("--gt", default="dataset/annotations/ground_truth.csv", help="File ground_truth.csv")
    parser.add_argument("--output", default="results", help="Folder output hasil")
    parser.add_argument("--seg", choices=["otsu", "hsv", "both"], default="both", help="Metode segmentasi")
    parser.add_argument("--coin_mm", type=float, default=25.0, help="Diameter koin referensi (mm)")
    parser.add_argument("--nominal", type=float, default=25.0, help="Ukuran nominal kubus OK (mm)")
    parser.add_argument("--tol", type=float, default=0.35, help="Toleransi OK/NG (mm)")
    parser.add_argument(
        "--parallax_factor",
        type=float,
        default=0.875,
        help="Faktor koreksi paralaks (H-h_cube)/(H-h_coin); set 1.0 untuk tanpa koreksi",
    )
    args = parser.parse_args()

    gt_df = pd.read_csv(args.gt).set_index("cube_id")
    methods = ["otsu", "hsv"] if args.seg == "both" else [args.seg]

    os.makedirs(os.path.join(args.output, "images"), exist_ok=True)
    for m in methods:
        os.makedirs(os.path.join(args.output, "images", f"annotated_{m}"), exist_ok=True)

    img_paths = sorted(
        glob.glob(os.path.join(args.input, "*.jpg"))
        + glob.glob(os.path.join(args.input, "*.jpeg"))
        + glob.glob(os.path.join(args.input, "*.png"))
    )

    records = []
    for ip in img_paths:
        fn = os.path.basename(ip)
        cube_id, kategori = parse_filename(fn)
        img_full = cv2.imread(ip)
        if img_full is None:
            continue

        img = crop_stand_margin(img_full, keep_ratio=0.82)
        mm_per_px, coin_info = find_coin(img, coin_mm=args.coin_mm)

        gt_row = gt_df.loc[cube_id] if cube_id in gt_df.index else None
        group = gt_row["group"] if gt_row is not None else "unknown"
        length_gt = float(gt_row["length_mm"]) if gt_row is not None else np.nan
        width_gt = float(gt_row["width_mm"]) if gt_row is not None else np.nan
        status_gt = gt_row["status"] if gt_row is not None else "UNKNOWN"

        for met in methods:
            mask = clean_mask(seg_otsu(img) if met == "otsu" else seg_hsv(img))
            res = measure_cube(mask, mm_per_px, parallax_scale=args.parallax_factor) if mm_per_px else None

            if res is not None:
                L_pred, W_pred, L_raw, W_raw, _, _ = res
                # Gunakan rata-rata dimensi (atau min untuk sensitivitas cacat tepi)
                dim_eval = (L_pred + W_pred) / 2.0
                abs_err = abs(dim_eval - length_gt) if not np.isnan(length_gt) else np.nan
                abs_err_raw = abs(((L_raw + W_raw) / 2.0) - length_gt) if not np.isnan(length_gt) else np.nan
                rel_err_pct = (abs_err / length_gt * 100.0) if not np.isnan(length_gt) else np.nan
                status_pred = "OK" if abs(dim_eval - args.nominal) <= args.tol else "NG"
            else:
                L_pred = W_pred = L_raw = W_raw = abs_err = abs_err_raw = rel_err_pct = np.nan
                status_pred = "FAIL"

            vis = annotate_image(img, coin_info, res, status_pred, met)
            cv2.imwrite(os.path.join(args.output, "images", f"annotated_{met}", fn), vis)

            records.append({
                "filename": fn,
                "cube_id": cube_id,
                "group": group,
                "kategori": kategori,
                "metode": met,
                "coin_ok": mm_per_px is not None,
                "length_raw_mm": round(L_raw, 2) if not np.isnan(L_raw) else np.nan,
                "width_raw_mm": round(W_raw, 2) if not np.isnan(W_raw) else np.nan,
                "length_pred": round(L_pred, 2) if not np.isnan(L_pred) else np.nan,
                "width_pred": round(W_pred, 2) if not np.isnan(W_pred) else np.nan,
                "length_gt": length_gt,
                "abs_err_raw_mm": round(abs_err_raw, 2) if not np.isnan(abs_err_raw) else np.nan,
                "abs_err_mm": round(abs_err, 2) if not np.isnan(abs_err) else np.nan,
                "rel_err_pct": round(rel_err_pct, 2) if not np.isnan(rel_err_pct) else np.nan,
                "status_pred": status_pred,
                "status_gt": status_gt,
            })

    df = pd.DataFrame(records)
    metrics_path = os.path.join(args.output, "metrics.csv")
    df.to_csv(metrics_path, index=False)

    # Ringkasan Evaluasi
    lines = []
    lines.append("=== RINGKASAN EVALUASI PROYEK P04 ===")
    lines.append(f"Total citra: {len(img_paths)} | Metode: {methods} | Coin: {args.coin_mm} mm | Parallax factor: {args.parallax_factor}")
    lines.append("\n1. MAE (mm) dan Error Relatif (%) per Metode & Kategori:")
    g1 = df.groupby(["metode", "kategori"]).agg(
        n=("filename", "count"),
        mae_raw_mm=("abs_err_raw_mm", "mean"),
        mae_corr_mm=("abs_err_mm", "mean"),
        rel_err_pct=("rel_err_pct", "mean"),
    ).round(2)
    lines.append(g1.to_string())

    lines.append("\n2. MAE (mm) per Metode & Kelompok Kubus:")
    g2 = df.groupby(["metode", "group"]).agg(
        n=("filename", "count"),
        mae_raw_mm=("abs_err_raw_mm", "mean"),
        mae_corr_mm=("abs_err_mm", "mean"),
        rel_err_pct=("rel_err_pct", "mean"),
    ).round(2)
    lines.append(g2.to_string())

    lines.append("\n3. Klasifikasi OK/NG (Precision, Recall, F1, Confusion Matrix):")
    for m in methods:
        cm = compute_classification_metrics(df[df["metode"] == m])
        lines.append(
            f"  [{m.upper()}] TP={cm['TP']} FP={cm['FP']} FN={cm['FN']} TN={cm['TN']} | "
            f"Acc={cm['accuracy']:.3f} Prec={cm['precision']:.3f} Rec={cm['recall']:.3f} F1={cm['f1']:.3f}"
        )

    summary_txt = "\n".join(lines)
    print(summary_txt)
    with open(os.path.join(args.output, "summary_report.txt"), "w") as f:
        f.write(summary_txt + "\n")

    if len(methods) == 2:
        generate_plots(df, args.input, os.path.join(args.output, "images"))
        print(f"\nGrafik & anotasi tersimpan di: {os.path.join(args.output, 'images')}")


if __name__ == "__main__":
    main()
