"""Tüm `--compare` oturumlarından tracker analizi: YOLO boşluğu kapatma, kopma, kesintisiz takip, işleme.

Örnek:
    python scripts/tracker_analiz.py
    python scripts/tracker_analiz.py outputs/kayitlar/tracker_analiz --fps 15 --zor-esik 60

Kök klasördeki her `<video>_<fps>fps_<tarih>/` oturumu okunur (aynı video+FPS için en yenisi).
Çıktılar `<kök>/_analiz/` klasörüne yazılır:
    ozet.md / ozet.csv        tracker × FPS havuz tablosu, tanımlar, 15↔30 sıralama
    saglamlik.md              boşluk kovaları, bir video dışarıda, zor videolar hariç
    bosluklar.csv             boşluk × tracker satırları (elle inceleme için)
    video_tablosu.csv         video × FPS × tracker ölçütleri
    denge.png                 işleme FPS'i ile doğrulanmış boşluk kapatma
    kopma_kesintisiz.png      kopma azalması ve kesintisiz takip
    bosluk_kovalari.png       boşluk süresine göre kapatma
    video_isi.png             video × tracker doğrulanmış kapatma
Tanımlar: src/uav_detection/gap_analysis.py.
"""

import argparse
import csv
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uav_detection import gap_analysis as ga  # noqa: E402
from uav_detection.recording import RECORD_DIRECTORY  # noqa: E402
from uav_detection.report import (FIGSIZE, DPI, GRID, INK, INK_2, MUTED, SHORT_NAMES, SURFACE,  # noqa: E402
                           _pyplot, _title)


DEFAULT_ROOT = RECORD_DIRECTORY / "tracker_analiz"
ORDER = list(SHORT_NAMES)
TRACKERS = [name for name in ORDER if name != ga.NO_TRACKER]
# FPS rengi (dataviz kategorik slot 1-2, açık tema, doğrulandı). Tracker kimliği etiketle verilir.
FPS_COLORS = {15: "#2a78d6", 30: "#eb6834"}
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
METRICS = (  # (anahtar, başlık, yüksek iyi mi)
    ("dogrulanmis_kapatma", "Doğrulanmış boşluk kapatma", True),
    ("tam_kopru", "Tam köprü", True),
    ("kayma", "Kayma", False),
    ("kopma_azalmasi", "Kopma azalması", True),
    ("kesintisiz_s", "Kesintisiz takip", True),
    ("isleme_fps", "İşleme FPS", True),
)


def name_of(tracker: str) -> str:
    return SHORT_NAMES.get(tracker, tracker)


def pct(value, digits=1) -> str:
    return "-" if value is None else f"{value * 100:.{digits}f}"


def num(value, digits=1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def fps_label(fps) -> str:
    return f"{fps:g} FPS"


# --- tablolar -------------------------------------------------------------------------------
SUMMARY_FIELDS = ("FPS", "Tracker", "Boşluk (adet / s)", "Doğrulanmış kapatma %", "Ham kapatma %",
                  "Yalnız tracker kutusu %", "Tam köprü %", "Kayma %", "Kopma (Σ / dk)", "Kopma azalması %",
                  "Kesintisiz takip s (× yalnız YOLO)", "En uzun takip s", "İşleme FPS",
                  "track ms med/p95")


def summary_row(fps, name, metrics) -> list[str]:
    gaps = "-" if name == ga.NO_TRACKER else f"{metrics['bosluk']} / {metrics['bosluk_s']:.1f}"
    ratio = metrics.get("kesintisiz_orani")
    return [
        fps_label(fps), name_of(name), gaps, pct(metrics.get("dogrulanmis_kapatma")),
        pct(metrics.get("ham_kapatma")), pct(metrics.get("tracker_kapatma")), pct(metrics.get("tam_kopru")),
        pct(metrics.get("kayma")), f"{metrics['kopma']} / {num(metrics['kopma_dk'], 2)}",
        "-" if name == ga.NO_TRACKER else pct(metrics.get("kopma_azalmasi")),
        f"{num(metrics['kesintisiz_s'])} (×{num(ratio, 2)})", num(metrics["en_uzun_s"]),
        num(metrics["isleme_fps"]), f"{num(metrics['track_ms_medyan'])}/{num(metrics['track_ms_p95'])}",
    ]


def markdown_table(headers, rows) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)]


def ordered(pooled: dict):
    return sorted(pooled.items(), key=lambda item: (item[0][0], ORDER.index(item[0][1])
                                                    if item[0][1] in ORDER else len(ORDER)))


def ranking_lines(pooled: dict, rates) -> list[str]:
    headers = ["Ölçüt", *(fps_label(rate) for rate in rates), "Aynı mı"]
    rows = []
    for key, title, higher in METRICS:
        orders = [ga.ranking(pooled, rate, key, higher) for rate in rates]
        rows.append([title, *(" > ".join(name_of(item) for item in order) for order in orders),
                     "evet" if len(rates) > 1 and all(order == orders[0] for order in orders) else
                     ("-" if len(rates) == 1 else "hayır")])
    return ["Sıralama en iyiden en kötüye (kayma için düşük olan iyi).", "", *markdown_table(headers, rows)]


DEFINITIONS = """## Tanımlar

- **YOLO boşluğu**: yalnız YOLO (`none`) koşusunda iki hedefli kare arasındaki hedefsiz kare dizisi. Aynı oturumdaki koşular aynı kareleri ve aynı YOLO tespitlerini içerir; boşluklar kare kare karşılaştırılır. 200 ms kilit toleransı burada uygulanmaz, 1 karelik boşluk da sayılır. Video sonunda biten boşluk YOLO dönmediği için doğrulanamaz; oranlara girmez.
- **Ham kapatma %**: boşluk karelerinde tracker koşusunun hedef gönderdiği süre / toplam boşluk süresi. Tracker'ın kapısıyla kabul edilen (yalnız YOLO'nun seçmediği) YOLO tespitleri de köprüdür; **Yalnız tracker kutusu %** bunları dışarıda bırakır.
- **Doğrulanmış kapatma %** (ana ölçüt): yalnız, köprünün son kutusu YOLO'nun boşluk sonunda döndüğü kutuya eşleşme kapısı içinde yakın olan boşluklardaki köprü süresi / toplam boşluk süresi. Uzakta biten köprü **kayma** sayılır.
- **Tam köprü %**: boşluktan önceki kare, tüm boşluk kareleri ve dönüş karesi hedefli, arada sıçrama veya iz değişimi yok.
- **Kopma / kesintisiz takip**: sistemin tanımı (200 ms kilit toleransı, sıçrama, iz değişimi). Kesintisiz takip = süre ağırlıklı ortalama dizi uzunluğu Σd²/Σd: rastgele bir takip anının içinde bulunduğu dizinin beklenen uzunluğu. Kopma azalması = 1 − Σkopma / Σkopma(yalnız YOLO).
- **İşleme FPS**: tüm videoların tüm kareleri üzerinden 1000 / ortalama `isleme_ms` (okuma → YOLO → tracker → çizim). Çevrimdışı ölçülür, gerçek işleme maliyetidir. Oturumlar farklı zamanlarda koştuğu için yalnız YOLO'nun FPS'i bile oturumdan oturuma değişir; tracker'ın kendi maliyeti için `track ms` (tracker güncelleme süresi) daha kararlıdır ve 15/30 FPS'te neredeyse aynıdır.
- Tüm oranlar videolar birleştirilerek (boşluk süresiyle ağırlıklı) hesaplanır; video başına düz ortalama alınmaz.
- **ByteTrack notu**: Kalman tahminleri (`tahmin: true`) hedef olarak gönderilmez; bu düzende ByteTrack'in boşluk kapatması tasarım gereği düşüktür.
"""


def write_summary(output: Path, pooled: dict, sessions, rates):
    rows = [summary_row(fps, name, metrics) for (fps, name), metrics in ordered(pooled)]
    with (output / "ozet.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUMMARY_FIELDS)
        writer.writerows(rows)
    videos = sorted({item.video for item in sessions})
    lines = ["# Tracker analizi — tüm videolar", "",
             f"Oturumlar: {len(sessions)} · videolar: {', '.join(videos)} · FPS: "
             f"{', '.join(fps_label(rate) for rate in rates)}", ""]
    for rate in rates:
        lines += [f"## {fps_label(rate)}", "",
                  *markdown_table(SUMMARY_FIELDS[1:], [row[1:] for row in rows if row[0] == fps_label(rate)]), ""]
    definitions = "\n".join(line for line in DEFINITIONS.splitlines()
                            if "bytetrack" in TRACKERS or "ByteTrack notu" not in line)
    lines += ["## 15 ↔ 30 FPS sıralaması", "", *ranking_lines(pooled, rates), "", definitions]
    text = "\n".join(lines)
    (output / "ozet.md").write_text(text, encoding="utf-8")
    return text


def write_robustness(output: Path, gaps, runs, rates, threshold):
    lines = ["# Sağlamlık kontrolleri", ""]
    buckets = ga.by_bucket(gaps)
    labels = [label for _, label in ga.BUCKETS]
    lines += ["## Boşluk süresine göre doğrulanmış kapatma %", "",
              "Kovalar filtre değildir; ana ölçüt tüm boşlukları kullanır. Parantez: boşluk sayısı.", ""]
    headers = ["FPS", "Tracker", *labels]
    rows = []
    for rate in rates:
        for name in TRACKERS:
            cells = []
            for label in labels:
                item = buckets.get((rate, name, label))
                cells.append("-" if item is None else f"{pct(item['dogrulanmis_kapatma'], 0)} ({item['bosluk']})")
            rows.append([fps_label(rate), name_of(name), *cells])
    lines += [*markdown_table(headers, rows), ""]

    lines += ["## Bir video dışarıda", "",
              "Her satırda o video çıkarılınca doğrulanmış kapatma sıralaması.", ""]
    lines += [*markdown_table(["FPS", "Çıkarılan", "Sıralama"], [
        [fps_label(item["fps"]), item["cikarilan"], " > ".join(name_of(name) for name in item["siralama"])]
        for item in ga.leave_one_out(gaps, runs)]), ""]

    hard = ga.hard_videos(runs, threshold)
    hard_names = ", ".join(f"{video} ({fps_label(fps)})" for fps, video in sorted(hard)) or "yok"
    kept_gaps = [item for item in gaps if (item["fps"], item["video"]) not in hard]
    kept_runs = [item for item in runs if (item["fps"], item["video"]) not in hard]
    pooled = ga.pool(kept_gaps, kept_runs)
    lines += [f"## Zor videolar hariç (yalnız YOLO hedef oranı < %{threshold * 100:.0f})", "",
              f"Çıkarılan: {hard_names}", "",
              *markdown_table(SUMMARY_FIELDS, [summary_row(fps, name, metrics)
                                               for (fps, name), metrics in ordered(pooled)]),
              "", *ranking_lines(pooled, rates), ""]
    (output / "saglamlik.md").write_text("\n".join(lines), encoding="utf-8")


def write_csv(path: Path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_video_table(output: Path, videos: dict):
    fields = ("video", "fps", "tracker", "bosluk", "bosluk_s", "dogrulanmis_kapatma", "ham_kapatma", "tam_kopru",
              "kayma", "kopma", "kopma_azalmasi", "kesintisiz_s", "en_uzun_s", "isleme_fps")
    rows = [{"video": video, "fps": fps, "tracker": name, **metrics}
            for (fps, video, name), metrics in sorted(videos.items())]
    write_csv(output / "video_tablosu.csv", fields, rows)


# --- grafikler ------------------------------------------------------------------------------
def _clean(axis):
    axis.grid(axis="y", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def _legend(figure, rates):
    from matplotlib.patches import Patch
    figure.legend(handles=[Patch(color=FPS_COLORS.get(rate, MUTED), label=fps_label(rate)) for rate in rates],
                  loc="upper right", bbox_to_anchor=(0.97, 0.95), ncol=len(rates), frameon=False, fontsize=14)


def _place_labels(axis, points):
    """Her etiketi sağ, sol, üst, alt adaylarından başka etiket ve noktayla çakışmayan ilkine yazar.

    Çakışma, çizilmiş metnin gerçek kutusuyla (ekran pikseli) denetlenir; eksen sınırları önceden kurulmalı.
    """
    candidates = ((14, 0, "left", "center"), (-14, 0, "right", "center"), (0, 16, "center", "bottom"),
                  (0, -16, "center", "top"), (14, 18, "left", "bottom"), (14, -18, "left", "top"))
    renderer = axis.figure.canvas.get_renderer()
    frame = axis.get_window_extent(renderer)
    markers = [axis.transData.transform((x, y)) for x, y, _, _ in points]
    placed = []
    for index, (x, y, _, name) in enumerate(points):
        label = f"{name_of(name)}\n%{y:.0f} · {x:.0f} FPS"
        for number, (dx, dy, ha, va) in enumerate(candidates):
            text = axis.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                                 fontsize=13, color=INK)
            box = text.get_window_extent(renderer).expanded(1.05, 1.1)
            clear = (frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)
                     and not any(box.overlaps(other) for other in placed)
                     and not any(box.x0 - 8 < mx < box.x1 + 8 and box.y0 - 8 < my < box.y1 + 8
                                 for other, (mx, my) in enumerate(markers) if other != index))
            if clear or number == len(candidates) - 1:
                placed.append(box)
                break
            text.remove()


def plot_tradeoff(path: Path, pooled: dict, videos: dict, rates, subtitle: str):
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    figure.subplots_adjust(left=0.09, right=0.96, top=0.8, bottom=0.12)
    _title(figure, "Hız ve boşluk kapatma", subtitle)
    for rate in rates:
        axis.axvline(rate, color=MUTED, linestyle=(0, (5, 4)), linewidth=2)
        axis.text(rate, 101, f" {fps_label(rate)} gerçek zaman", color=INK_2, fontsize=13, va="bottom")
    points = []
    for (rate, name), metrics in ordered(pooled):
        x = metrics["isleme_fps"] or 0
        y = 0.0 if name == ga.NO_TRACKER else (metrics.get("dogrulanmis_kapatma") or 0) * 100
        spread = [videos[key]["dogrulanmis_kapatma"] * 100 for key in videos
                  if key[0] == rate and key[2] == name and videos[key].get("dogrulanmis_kapatma") is not None]
        if len(spread) >= 2:
            low, _, high = statistics.quantiles(spread, n=4, method="inclusive")
            axis.vlines(x, low, high, color=FPS_COLORS.get(rate, MUTED), linewidth=2, alpha=0.45, zorder=2)
        axis.scatter([x], [y], s=200, color=FPS_COLORS.get(rate, MUTED), edgecolors=SURFACE, linewidths=2,
                     zorder=3)
        points.append((x, y, rate, name))
    axis.set_xlim(0, max([item[0] for item in points] + list(rates)) * 1.2)
    axis.set_ylim(-8, 105)
    _place_labels(axis, points)
    axis.set_xlabel("İşleme FPS (tüm kareler, yüksek = hızlı)")
    axis.set_ylabel("Doğrulanmış boşluk kapatma %")
    _clean(axis)
    axis.grid(axis="x", color=GRID, linewidth=1)
    _legend(figure, rates)
    figure.text(0.96, 0.03, "Dikey çizgi: videolar arası çeyrekler aralığı. Sağ üst: hem hızlı hem boşluğu kapatıyor.",
                ha="right", color=INK_2, fontsize=12)
    figure.savefig(path)
    plt.close(figure)


def _grouped_bars(axis, names, rates, values, fmt):
    width = 0.8 / len(rates)
    for offset, rate in enumerate(rates):
        xs = [index + (offset - (len(rates) - 1) / 2) * width for index in range(len(names))]
        ys = [values.get((rate, name)) for name in names]
        axis.bar(xs, [value or 0 for value in ys], width=width - 0.03, color=FPS_COLORS.get(rate, MUTED),
                 edgecolor=SURFACE, linewidth=2)
        for x, value in zip(xs, ys):
            if value is not None:
                axis.text(x, max(value, 0), fmt(value), ha="center", va="bottom", fontsize=12, color=INK)
    axis.set_xticks(range(len(names)), [name_of(name) for name in names], fontsize=14, color=INK)
    axis.axhline(0, color=MUTED, linewidth=1)
    _clean(axis)


def plot_breaks(path: Path, pooled: dict, rates, subtitle: str):
    plt = _pyplot()
    figure, (left, right) = plt.subplots(1, 2, figsize=FIGSIZE, dpi=DPI)
    figure.subplots_adjust(left=0.07, right=0.97, top=0.75, bottom=0.1, wspace=0.22)
    _title(figure, "Kopma ve kesintisiz takip", subtitle)
    reduction = {key: metrics["kopma_azalmasi"] * 100 for key, metrics in pooled.items()
                 if key[1] != ga.NO_TRACKER and metrics.get("kopma_azalmasi") is not None}
    _grouped_bars(left, TRACKERS, rates, reduction, lambda value: f"%{value:.0f}")
    left.set_title("Kopma azalması (yalnız YOLO'ya göre)", fontsize=16, color=INK, loc="left")
    left.set_ylabel("%")
    durations = {key: metrics["kesintisiz_s"] for key, metrics in pooled.items() if metrics.get("kesintisiz_s")}
    _grouped_bars(right, ORDER, rates, durations, lambda value: f"{value:.1f}")
    right.set_title("Kesintisiz takip (süre ağırlıklı ort., sn)", fontsize=16, color=INK, loc="left")
    right.set_ylabel("sn")
    _legend(figure, rates)
    figure.savefig(path)
    plt.close(figure)


def plot_buckets(path: Path, gaps, rates, subtitle: str):
    plt = _pyplot()
    buckets = ga.by_bucket(gaps)
    labels = [label for _, label in ga.BUCKETS]
    figure, axes = plt.subplots(1, len(TRACKERS), figsize=FIGSIZE, dpi=DPI, sharey=True)
    figure.subplots_adjust(left=0.06, right=0.98, top=0.75, bottom=0.16, wspace=0.08)
    _title(figure, "Boşluk süresine göre kapatma", subtitle)
    for axis, name in zip(axes, TRACKERS):
        values = {}
        for rate in rates:
            for index, label in enumerate(labels):
                item = buckets.get((rate, name, label))
                if item and item["dogrulanmis_kapatma"] is not None:
                    values[rate, index] = item["dogrulanmis_kapatma"] * 100
        width = 0.8 / len(rates)
        for offset, rate in enumerate(rates):
            xs = [index + (offset - (len(rates) - 1) / 2) * width for index in range(len(labels))]
            axis.bar(xs, [values.get((rate, index), 0) for index in range(len(labels))], width=width - 0.03,
                     color=FPS_COLORS.get(rate, MUTED), edgecolor=SURFACE, linewidth=2)
        counts = []
        for label in labels:
            numbers = [buckets[rate, name, label]["bosluk"] for rate in rates if (rate, name, label) in buckets]
            counts.append("/".join(str(item) for item in numbers))
        axis.set_xticks(range(len(labels)), [f"{label}\n({count})" for label, count in zip(labels, counts)],
                        fontsize=11, color=INK_2)
        axis.set_title(name_of(name), fontsize=16, color=INK, loc="left")
        axis.set_ylim(0, 105)
        _clean(axis)
    axes[0].set_ylabel("Doğrulanmış kapatma %")
    _legend(figure, rates)
    figure.text(0.06, 0.03, "Parantez: boşluk sayısı (15/30 FPS). Kovalar filtre değildir.", color=INK_2, fontsize=12)
    figure.savefig(path)
    plt.close(figure)


def plot_heatmap(path: Path, videos: dict, rates, subtitle: str):
    plt = _pyplot()
    from matplotlib.colors import ListedColormap
    names = sorted({key[1] for key in videos})
    figure, axes = plt.subplots(1, len(rates), figsize=FIGSIZE, dpi=DPI, squeeze=False)
    figure.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.08, wspace=0.25)
    _title(figure, "Videoya göre doğrulanmış boşluk kapatma %", subtitle)
    colormap = ListedColormap(SEQUENTIAL)
    for axis, rate in zip(axes[0], rates):
        grid = [[(videos.get((rate, video, name)) or {}).get("dogrulanmis_kapatma") for name in TRACKERS]
                for video in names]
        shown = [[float("nan") if value is None else value * 100 for value in row] for row in grid]
        axis.imshow(shown, cmap=colormap, vmin=0, vmax=100, aspect="auto")
        for row, values in enumerate(grid):
            for column, value in enumerate(values):
                text = "-" if value is None else f"{value * 100:.0f}"
                light = value is not None and value * 100 >= 55
                count = (videos.get((rate, names[row], TRACKERS[column])) or {}).get("bosluk")
                axis.text(column, row, f"{text}\n({count})" if count is not None else text, ha="center",
                          va="center", fontsize=12, color=SURFACE if light else INK)
        axis.set_xticks(range(len(TRACKERS)), [name_of(name) for name in TRACKERS], fontsize=12, color=INK)
        axis.set_yticks(range(len(names)), names, fontsize=13, color=INK)
        axis.set_title(fps_label(rate), fontsize=16, color=INK, loc="left")
        axis.tick_params(length=0)
        for side in axis.spines.values():
            side.set_visible(False)
        axis.set_xticks([x - 0.5 for x in range(1, len(TRACKERS))], minor=True)
        axis.set_yticks([y - 0.5 for y in range(1, len(names))], minor=True)
        axis.grid(which="minor", color=SURFACE, linewidth=2)
        axis.tick_params(which="minor", length=0)
    figure.text(0.13, 0.02, "Parantez: o videodaki boşluk sayısı.", color=INK_2, fontsize=12)
    figure.savefig(path)
    plt.close(figure)


# --- ana ------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kok", nargs="?", type=Path, default=DEFAULT_ROOT, help="Oturumların kök klasörü.")
    parser.add_argument("--fps", type=float, action="append", help="Yalnız bu FPS (tekrarlanabilir).")
    parser.add_argument("--zor-esik", type=float, default=60,
                        help="Yalnız YOLO hedef oranı bu yüzdenin altındaki oturumlar 'zor' sayılır.")
    parser.add_argument("--cikti", type=Path, help="Çıktı klasörü (varsayılan <kök>/_analiz).")
    parser.add_argument("--haric", action="append", default=[], choices=TRACKERS,
                        help="Bu tracker'ı analizden çıkar (tekrarlanabilir, ör. --haric bytetrack).")
    args = parser.parse_args()
    for name in args.haric:
        ORDER.remove(name)
        TRACKERS.remove(name)

    sessions = []
    for folder in ga.find_sessions(args.kok):
        try:
            session = ga.load_session(folder)
        except (OSError, ValueError) as exc:
            print(f"Atlandı: {exc}")
            continue
        if args.fps and session.fps not in args.fps:
            continue
        for name in args.haric:
            session.runs.pop(name, None)
        sessions.append(session)
        print(f"{folder.name}: {len(session.runs)} koşu, yalnız YOLO hedef %{session.yolo_coverage * 100:.0f}")
    if not sessions:
        parser.exit(1, "Oturum bulunamadı.\n")

    gaps = [row for session in sessions for row in ga.gap_rows(session)]
    runs = [row for session in sessions for row in ga.run_rows(session)]
    rates = sorted({session.fps for session in sessions})
    pooled = ga.pool(gaps, runs)
    videos = ga.by_video(gaps, runs)

    output = args.cikti or args.kok / "_analiz"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "bosluklar.csv", ga.GAP_FIELDS, gaps)
    write_video_table(output, videos)
    text = write_summary(output, pooled, sessions, rates)
    write_robustness(output, gaps, runs, rates, args.zor_esik / 100)
    subtitle = (f"{len({item.video for item in sessions})} video · {len(sessions)} oturum · "
                f"{', '.join(fps_label(rate) for rate in rates)} · tüm videolar birleştirildi")
    plot_tradeoff(output / "denge.png", pooled, videos, rates, subtitle)
    plot_breaks(output / "kopma_kesintisiz.png", pooled, rates, subtitle)
    plot_buckets(output / "bosluk_kovalari.png", gaps, rates, subtitle)
    plot_heatmap(output / "video_isi.png", videos, rates, subtitle)
    print(text.split("## Tanımlar")[0])
    print(f"Analiz klasörü: {output}")


if __name__ == "__main__":
    main()
