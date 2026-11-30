import argparse
import csv
import cv2
from pathlib import Path
from segmentation import seg_otsu, seg_hsv, clean
from calibration import find_coin
from measurement import measure_cube


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="dataset/raw")
    parser.add_argument("--seg", choices=["otsu", "hsv"], required=True)
    parser.add_argument(
        "--coin_mm", type=float, required=True,
        help="Diameter koin hasil pengukuran jangka sorong dalam mm"
    )
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path("results/images")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.seg == "otsu":
        segment_function = seg_otsu
    else:
        segment_function = seg_hsv

    rows = []

    image_paths = sorted(
        list(input_dir.glob("*.jpg")) +
        list(input_dir.glob("*.jpeg")) +
        list(input_dir.glob("*.png"))
    )

    for image_path in image_paths:
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Gagal membaca: {image_path.name}")
            continue

        coin_result = find_coin(image, args.coin_mm)

        if coin_result is None:
            print(f"Koin tidak terdeteksi: {image_path.name}")
            rows.append([image_path.name, args.seg, "", "", "gagal_kalibrasi"])
            continue

        mm_per_px, (coin_x, coin_y, coin_radius) = coin_result
        cube_mask = clean(segment_function(image))
        coin_exclusion_radius = coin_radius + 3
        cv2.circle(cube_mask, (coin_x, coin_y), coin_exclusion_radius, 0, thickness=-1)
        mask_dir = Path("results/masks")
        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_path = mask_dir / f"{image_path.stem}_{args.seg}_mask.png"
        
        cv2.imwrite(str(mask_path), cube_mask)

        if mm_per_px is None:
            print(f"Koin tidak terdeteksi: {image_path.name}")
            rows.append([image_path.name, args.seg, "", "", "gagal_kalibrasi"])
            continue

        result = measure_cube(cube_mask, mm_per_px, coin_radius)

        if result is None:
            print(f"Kubus tidak terdeteksi: {image_path.name}")
            rows.append([image_path.name, args.seg, "", "", "gagal_deteksi"])
            continue

        length_mm, width_mm, box = result

        annotated = image.copy()
        cv2.circle(annotated, (coin_x, coin_y), coin_radius, (255, 0, 0), 2,)
        cv2.polylines(annotated, [box], isClosed=True, color=(0, 255, 0), thickness=2,)

        label = f"{length_mm:.1f} x {width_mm:.1f} mm"
        cv2.putText(
            annotated, label, (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
        )

        output_path = output_dir / f"{image_path.stem}_{args.seg}.jpg"
        cv2.imwrite(str(output_path), annotated)

        rows.append([
            image_path.name, args.seg,
            f"{length_mm:.2f}", f"{width_mm:.2f}", "berhasil"
        ])

        print(f"{image_path.name}: {length_mm:.2f} x {width_mm:.2f} mm")

    metrics_path = Path(f"results/predictions_{args.seg}.csv")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "filename", "metode", "length_pred_mm",
            "width_pred_mm", "status_proses"
        ])
        writer.writerows(rows)

    print(f"Hasil CSV tersimpan di: {metrics_path}")
    print(f"Gambar anotasi tersimpan di: {output_dir}")

if __name__ == "__main__":
    main()
