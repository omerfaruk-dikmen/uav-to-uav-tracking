"""Kayıtlardan tracker karşılaştırma raporu: ayrıntı tablosu, sunum tablosu ve grafikler.

`build_report` bir oturum klasörüne (`outputs/kayitlar/<video>_<fps>fps_<tarih-saat>/`) şunları yazar:
    karsilastirma_<video>.md / .csv   tüm ölçütler ve tanımlar
    adaylar_<video>.csv               yanlış kilitlenme adayları (yanlis_mi: E/H elle doldurulur)
    sunum_tablo.md / sunum_tablo.png  slayt için 6 sütunluk tablo, her sütunda en iyi değer kalın
    sunum_zaman.png                   her tracker bir satır: nihai hedefin olduğu anlar, kilitler, adaylar
    sunum_denge.png                   işleme FPS'i ile hedef kapsama oranı
Kullanılır: `uav_detection.sender --compare` ve `scripts/kayit_karsilastir.py`. Ölçütler: evaluation.py.
"""

import csv
import json
from pathlib import Path
import re
import time

from . import evaluation
from .recording import RECORD_DIRECTORY, SUMMARY_FILE, read_recording
from .tracking import CHOICES


CANDIDATE_FIELDS = ("tracker", "kayit", "aday_no", "tur", "video_sn", "bitis_sn", "kare", "zaman_ms",
                    "hedefe_yansidi", "kilit_no", "kilit_sonuc", "aciklama", "yanlis_mi")
TABLE_FIELDS = (
    "Tracker", "Kare", "Hedef %", "En uzun takip (s)", "Ort. takip (s)", "Kopma",
    "Kilit başl./tamam./koptu", "Yanlış kilit (doğrul.)", "Şüpheli kilit", "Yanlış kilit adayı",
    "Tracker kayması", "İşleme FPS", "predict ms med/p95", "track ms med/p95", "Gönderim FPS",
)
SLIDE_FIELDS = ("Tracker", "Hedef kapsama %", "En uzun kesintisiz takip (s)", "Kopma",
                "Kilit (tamam./başl.)", "Yanlış kilitlenme", "İşleme FPS (tracker ms)")
SHORT_NAMES = {"none": "Yalnız YOLO", "kcf": "KCF", "csrt": "CSRT", "lucas_kanade": "Lucas–Kanade",
               "bytetrack": "ByteTrack"}

# Renkler: dataviz referans paleti, açık tema. Tracker kimliği satır/etiketle verilir; tek mavi ton yeter.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
YOLO_BLUE, TRACKER_BLUE, CRITICAL = "#2a78d6", "#86b6ef", "#d03b3b"
FIGSIZE, DPI = (16, 9), 100


# --- kayıt seçimi ---------------------------------------------------------------------------
# Oturum adı soneki: isteğe bağlı `<fps>fps_` + tarih[-saat[-sıra]] (eski: yalnız tarih).
SESSION_STAMP = re.compile(r"(?:[\d.]+fps_)?(\d{8}(?:-\d{6}(?:-\d+)?)?)")


def runs_in(path: Path) -> list[Path]:
    """Kayıt klasörü kendisi; oturum klasörüyse içindeki her tracker için en yeni kayıt."""
    path = Path(path)
    if (path / SUMMARY_FILE).is_file():
        return [path]
    newest = {}
    for summary_path in path.glob(f"*/{SUMMARY_FILE}"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        current = newest.get(summary["tracker"])
        if current is None or summary["baslangic"] > current[0]:
            newest[summary["tracker"]] = (summary["baslangic"], summary_path.parent)
    return [folder for _, folder in newest.values()]


def find_runs(root: Path, video: str) -> list[Path]:
    """Videonun en yeni oturum klasöründeki kayıtlar (`<video>_<fps>fps_<tarih-saat>`; eski adlar da)."""
    sessions = []
    for path in Path(root).glob(f"{video}_*"):
        found = SESSION_STAMP.fullmatch(path.name[len(video) + 1:])
        if path.is_dir() and found:
            sessions.append((found.group(1), path))  # FPS'e değil zamana göre sırala.
    return runs_in(max(sessions)[1]) if sessions else []


def read_verdicts(path: Path) -> dict:
    """Önceki aday listesindeki E/H işaretleri: (kayıt, tür, zaman_ms) → E/H."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {(row["kayit"], row["tur"], int(row["zaman_ms"])): row["yanlis_mi"].strip().upper()[:1]
                for row in csv.DictReader(handle) if row.get("yanlis_mi", "").strip()}


# --- tablolar -------------------------------------------------------------------------------
def number(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def table_row(result: evaluation.RunResult) -> list[str]:
    durations = result.durations_s()
    locks = result.lock_counts()
    verified, suspicious = result.false_locks()
    timing = result.timing
    drift = sum(item.kind in ("onaysiz_kayma", "takip_birakildi") for item in result.candidates)
    return [
        CHOICES.get(result.tracker, result.tracker), str(result.frames), f"{result.coverage * 100:.1f}",
        number(max(durations, default=None)), number(sum(durations) / len(durations) if durations else None),
        str(result.breaks), f"{locks['baslayan']}/{locks['TAMAMLANDI']}/{locks['KOPTU']}",
        str(verified), str(suspicious), str(len(result.target_candidates())), str(drift),
        number(timing["isleme_fps"]),
        f"{number(timing['predict_ms_medyan'])}/{number(timing['predict_ms_p95'])}",
        f"{number(timing['track_ms_medyan'])}/{number(timing['track_ms_p95'])}",
        number(timing["gonderim_fps"]),
    ]


def false_lock_text(result: evaluation.RunResult) -> str:
    """Doğrulanmış sayı; bakılmamış adaylı kilit varsa '?' ile — sıfır gibi görünmesin."""
    verified, suspicious = result.false_locks()
    if not suspicious:
        return str(verified)
    prefix = f"≥{verified}" if verified else "?"
    return f"{prefix} ({suspicious} şüpheli)"


def slide_rows(results) -> tuple[list[list[str]], list[set[int]]]:
    """Sunum tablosu satırları ve her satırda en iyi değeri taşıyan sütun indeksleri."""
    rows, scores = [], []
    for result in results:
        durations = result.durations_s()
        locks = result.lock_counts()
        verified, suspicious = result.false_locks()
        timing = result.timing
        track = timing["track_ms_medyan"]
        rows.append([
            SHORT_NAMES.get(result.tracker, result.tracker), f"{result.coverage * 100:.1f}",
            number(max(durations, default=None)), str(result.breaks),
            f"{locks['TAMAMLANDI']}/{locks['baslayan']}", false_lock_text(result),
            number(timing["isleme_fps"]) + ("" if track is None else f" ({track:.1f})"),
        ])
        # Büyük iyi: pozitif; küçük iyi: negatif. None: karşılaştırılmaz.
        scores.append([
            result.coverage, max(durations, default=None), -result.breaks, locks["TAMAMLANDI"],
            None if suspicious else -verified, timing["isleme_fps"],
        ])
    best = [set() for _ in rows]
    for column in range(len(scores[0]) if scores else 0):
        values = [row[column] for row in scores]
        if any(value is None for value in values):
            continue
        top = max(values)
        if values.count(top) == len(values):
            continue  # Herkes eşitse vurgulanacak bir fark yok.
        for index, value in enumerate(values):
            if value == top:
                best[index].add(column + 1)
    return rows, best


def context_line(results, video: str) -> str:
    fps = ", ".join(sorted({f"{item.target_fps:g}" for item in results}))
    seconds = max((item.target_track[-1][0] / 1000 for item in results if item.target_track), default=0)
    return f"Video: {video} · {seconds:.0f} sn · işlenen {fps} FPS · tüm tracker'lar aynı kareleri işler"


def slide_markdown(results, video: str) -> str:
    rows, best = slide_rows(results)
    body = [[f"**{cell}**" if index in marks else cell for index, cell in enumerate(row)]
            for row, marks in zip(rows, best)]
    return "\n".join([
        f"# Tracker karşılaştırması — {video}", "", context_line(results, video), "",
        "| " + " | ".join(SLIDE_FIELDS) + " |", "|" + "---|" * len(SLIDE_FIELDS),
        *("| " + " | ".join(row) + " |" for row in body), "",
        "Kalın: o sütunda en iyi değer. Yanlış kilitlenme \"?\": aday listesinde henüz bakılmamış "
        "şüpheli kilit var (adaylar_<video>.csv, yanlis_mi = E/H).", "",
    ])


def detail_markdown(results, rows, video: str) -> str:
    lines = [
        f"# Tracker karşılaştırması — {video}", "",
        f"Kayıtlar: {', '.join(item.name for item in results)}  ",
        context_line(results, video) + "; takip ölçütleri video zamanıyla ölçülür, bilgisayar hızından bağımsızdır.",
        "", "| " + " | ".join(TABLE_FIELDS) + " |", "|" + "---|" * len(TABLE_FIELDS),
        *("| " + " | ".join(row) + " |" for row in rows), "",
        "## Tanımlar", "",
        "- **İşleme FPS**: 1000 / ortalama kare işleme süresi (okuma → YOLO → tracker → çizim). "
        "Gönderim ve FPS sınırı beklemesi hariç. Gönderim FPS'i göndericideki --fps seçimiyle sınırlıdır.",
        "- **Kesintisiz takip**: nihai hedefin gönderildiği kare dizisi; 200 ms'yi aşan hedefsiz boşluk, "
        "hedef sıçraması veya iz değişimi diziyi bitirir. **Kopma**: video sonundan önce biten dizi sayısı.",
        "- **Kilit**: kayıtlı mesajlar yer istasyonunun kilit hakemine verildi (4 sn, 200 ms tolerans).",
        "- **Yanlış kilit adayı**: hedef sıçraması, iz değişimi, 500 ms'den kısa yalıtık hedef veya nihai "
        "hedefe yansıyan YOLO onaysız tracker kayması. Yer gerçeği olmadığından adaylar kayıtlı videoda "
        "elle doğrulanır. **Yanlış kilit (doğrul.)**: içinde E işaretli aday olan kilit denemesi; "
        "**Şüpheli kilit**: içinde henüz bakılmamış aday olan deneme.",
        "- **Tracker kayması**: YOLO onayı olmadan sürdükten sonra uzakta düzeltilen veya bırakılan "
        "tracker dizisi (nihai hedefe yansımasa da sayılır).", "",
    ]
    incomplete = [item.name for item in results if not item.complete]
    if incomplete:
        lines += [f"Uyarı: tamamlanmamış geçiş kullanıldı: {', '.join(incomplete)}", ""]
    return "\n".join(lines)


# --- grafikler ------------------------------------------------------------------------------
def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15, "text.color": INK, "axes.labelcolor": INK_2,
        "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    })
    return plt


def _title(figure, text: str, subtitle: str):
    figure.text(0.04, 0.95, text, fontsize=24, fontweight="bold", color=INK, va="top")
    figure.text(0.04, 0.895, subtitle, fontsize=15, color=INK_2, va="top")


def _runs(track, source: str, step_ms: float):
    """Aynı kaynaklı ardışık karelerden (başlangıç_s, süre_s) dilimleri."""
    spans, start, last = [], None, None
    for time_ms, kind in track:
        if kind == source and start is not None and time_ms - last <= step_ms * 1.5:
            last = time_ms
            continue
        if start is not None:
            spans.append((start / 1000, (last - start + step_ms) / 1000))
            start = None
        if kind == source:
            start = last = time_ms
    if start is not None:
        spans.append((start / 1000, (last - start + step_ms) / 1000))
    return spans


def plot_timeline(results, video: str, path: Path):
    plt = _pyplot()
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    figure, axis = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    figure.subplots_adjust(left=0.15, right=0.97, top=0.78, bottom=0.12)
    _title(figure, "Takip zaman çizelgesi", context_line(results, video))
    lanes = list(reversed(results))
    for lane, result in enumerate(lanes):
        # 2 px yüzey boşluğu: dilimler arasına ince kenar.
        for source, color in (("yolo", YOLO_BLUE), ("tracker", TRACKER_BLUE)):
            axis.broken_barh(_runs(result.target_track, source, result.nominal_ms), (lane - 0.3, 0.6),
                             facecolors=color, edgecolor=SURFACE, linewidth=1)
        for lock in result.locks:
            if lock.result == "TAMAMLANDI":
                # Şeridin ortasında, yüzey renkli halkayla: hangi satıra ait olduğu karışmasın.
                axis.text(lock.last_ms / 1000, lane, "✓", ha="center", va="center", fontsize=24,
                          fontweight="bold", color=INK, zorder=4,
                          path_effects=[patheffects.withStroke(linewidth=5, foreground=SURFACE)])
        marks = [item.time_ms / 1000 for item in result.target_candidates()]
        if marks:
            axis.scatter(marks, [lane - 0.42] * len(marks), marker="^", s=110, color=CRITICAL,
                         edgecolors=SURFACE, linewidths=2, zorder=3)
    axis.set_yticks(range(len(lanes)), [SHORT_NAMES.get(item.tracker, item.tracker) for item in lanes],
                    fontsize=17, color=INK)
    axis.set_ylim(-0.7, len(lanes) - 0.3)
    axis.set_xlabel("Video zamanı (sn)")
    end = max((item.target_track[-1][0] / 1000 + item.nominal_ms / 1000 for item in results if item.target_track),
              default=1)
    axis.set_xlim(0, end)
    axis.grid(axis="x", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.tick_params(axis="y", length=0)
    figure.legend(handles=[
        Patch(color=YOLO_BLUE, label="Hedef var (YOLO onaylı)"),
        Patch(color=TRACKER_BLUE, label="Hedef var (yalnız tracker)"),
        Line2D([], [], linestyle="", marker="$✓$", markersize=14, color=INK, label="Tamamlanan kilit (4 sn)"),
        Line2D([], [], linestyle="", marker="^", markersize=11, color=CRITICAL, label="Yanlış kilit adayı"),
    ], loc="upper right", bbox_to_anchor=(0.97, 0.9), ncol=2, frameon=False, fontsize=14)
    figure.savefig(path)
    plt.close(figure)


def plot_tradeoff(results, video: str, path: Path):
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    figure.subplots_adjust(left=0.1, right=0.95, top=0.8, bottom=0.12)
    _title(figure, "Hız ve takip dengesi", context_line(results, video))
    points = [(item.timing["isleme_fps"] or 0, item.coverage * 100, item) for item in results]
    limit = max(item.target_fps for item in results)
    axis.axvline(limit, color=MUTED, linestyle=(0, (5, 4)), linewidth=2)
    axis.text(limit, 101, f" gerçek zaman sınırı ({limit:g} FPS)", color=INK_2, fontsize=13, va="bottom")
    axis.scatter([x for x, _, _ in points], [y for _, y, _ in points], s=220, color=YOLO_BLUE,
                 edgecolors=SURFACE, linewidths=2, zorder=3)
    for x, y, item in points:
        # Sağında yakın bir nokta varsa etiket sola yazılır; çakışma olmasın.
        crowded = any(0 < other_x - x < 8 and abs(other_y - y) < 12 for other_x, other_y, _ in points)
        axis.annotate(f"{SHORT_NAMES.get(item.tracker, item.tracker)}\n%{y:.0f} · {x:.0f} FPS", (x, y),
                      xytext=(-14 if crowded else 14, 0), textcoords="offset points", va="center",
                      ha="right" if crowded else "left", fontsize=15, color=INK)
    right = max([x for x, _, _ in points] + [limit]) * 1.25
    axis.set_xlim(0, right)
    axis.set_ylim(0, 105)
    axis.set_xlabel("İşleme FPS (yüksek = hızlı)")
    axis.set_ylabel("Hedef kapsama % (yüksek = daha çok takip)")
    axis.grid(color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.text(0.95, 0.03, "Sağ üst köşe: hem hızlı hem kesintisiz.", ha="right", color=INK_2, fontsize=13)
    figure.savefig(path)
    plt.close(figure)


def plot_table(results, video: str, path: Path):
    plt = _pyplot()
    rows, best = slide_rows(results)
    figure = plt.figure(figsize=FIGSIZE, dpi=DPI)
    _title(figure, "Tracker karşılaştırması", context_line(results, video))
    axis = figure.add_axes((0.04, 0.12, 0.92, 0.7))
    axis.axis("off")
    headers = ["Tracker", "Hedef\nkapsama %", "En uzun kesintisiz\ntakip (s)", "Kopma",
               "Kilit\n(tamam./başl.)", "Yanlış\nkilitlenme", "İşleme FPS\n(tracker ms)"]
    table = axis.table(cellText=rows, colLabels=headers, loc="upper center", cellLoc="center",
                       colWidths=[0.17, 0.12, 0.15, 0.08, 0.13, 0.17, 0.18])
    table.auto_set_font_size(False)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(1)
        cell.set_height(0.14 if row == 0 else 0.12)
        cell.get_text().set_fontsize(15 if row == 0 else 18)
        if row == 0:
            cell.set_facecolor("#f0efec")
            cell.get_text().set_color(INK_2)
            cell.get_text().set_fontweight("bold")
            continue
        cell.set_facecolor(SURFACE)
        cell.get_text().set_color(INK)
        if column == 0:
            cell.get_text().set_fontweight("bold")
            cell.set_text_props(ha="left")
            cell.PAD = 0.04
        elif column in best[row - 1]:
            cell.get_text().set_fontweight("bold")
            cell.set_facecolor("#cde2fb")
    figure.text(0.04, 0.05, "Vurgulu: o sütunda en iyi değer. Yanlış kilitlenme \"?\": aday listesinde "
                "bakılmamış şüpheli kilit var.", color=INK_2, fontsize=13)
    figure.savefig(path)
    plt.close(figure)


# --- rapor ----------------------------------------------------------------------------------
def build_report(folders, output: Path | None = None, *, quiet: bool = False) -> dict:
    """Kayıt klasörlerinden tüm rapor dosyalarını yazar; yazılan yolları döndürür."""
    folders = [Path(folder) for folder in folders]
    if not folders:
        raise ValueError("Rapor için kayıt yok.")
    loaded = [(folder.name, *read_recording(folder)) for folder in folders]
    videos = {Path(summary["video"]).stem for _, summary, _ in loaded}
    if len(videos) != 1:
        raise ValueError(f"Kayıtlar farklı videolardan: {', '.join(sorted(videos))}")
    video = videos.pop()
    order = list(CHOICES)
    loaded.sort(key=lambda item: order.index(item[1]["tracker"]) if item[1]["tracker"] in order else len(order))
    if output is None:
        # Kayıtların ortak oturum klasörü. Farklı oturumlardan birleştiriliyorsa hiçbir oturumun
        # raporu ezilmesin diye yeni bir birleşik klasör açılır.
        parents = {folder.resolve().parent for folder in folders}
        output = (parents.pop() if len(parents) == 1
                  else RECORD_DIRECTORY / f"{video}_birlesik_{time.strftime('%Y%m%d-%H%M%S')}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    candidates_path = output / f"adaylar_{video}.csv"
    verdicts = read_verdicts(candidates_path)
    results = []
    for name, summary, rows in loaded:
        own = {(kind, ms): value for (run, kind, ms), value in verdicts.items() if run == name}
        results.append(evaluation.evaluate(name, summary, rows, own))
    warnings = []
    if len({item.target_fps for item in results}) > 1:
        warnings.append("Kayıtlar farklı FPS ile işlenmiş; aynı kareler karşılaştırılmıyor.")
    if len({item.frames for item in results}) > 1:
        counts = ", ".join(f"{SHORT_NAMES.get(item.tracker, item.tracker)} {item.frames}" for item in results)
        warnings.append(f"Kayıtların kare sayısı farklı ({counts}); yarım veya kısa bir kayıt karışmış olabilir.")
    notes = "".join(f"**Uyarı:** {warning}\n\n" for warning in warnings)

    rows = [table_row(item) for item in results]
    paths = {
        "ayrinti_md": output / f"karsilastirma_{video}.md", "ayrinti_csv": output / f"karsilastirma_{video}.csv",
        "adaylar": candidates_path, "sunum_md": output / "sunum_tablo.md",
        "sunum_tablo": output / "sunum_tablo.png", "sunum_zaman": output / "sunum_zaman.png",
        "sunum_denge": output / "sunum_denge.png",
    }
    detail = detail_markdown(results, rows, video) + notes
    paths["ayrinti_md"].write_text(detail, encoding="utf-8")
    with paths["ayrinti_csv"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(TABLE_FIELDS)
        writer.writerows(rows)
    with candidates_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CANDIDATE_FIELDS)
        for result in results:
            for index, item in enumerate(result.candidates, 1):
                writer.writerow((
                    result.tracker, result.name, index, item.kind, f"{item.time_ms / 1000:.2f}",
                    "" if item.end_ms is None else f"{item.end_ms / 1000:.2f}", item.frame, item.time_ms,
                    "E" if item.affects_target else "H", item.lock_no or "", item.lock_result, item.note,
                    item.verdict,
                ))
    slide = slide_markdown(results, video) + notes
    paths["sunum_md"].write_text(slide, encoding="utf-8")
    plot_table(results, video, paths["sunum_tablo"])
    plot_timeline(results, video, paths["sunum_zaman"])
    plot_tradeoff(results, video, paths["sunum_denge"])
    if not quiet:
        print(slide)
        for warning in warnings:
            print(f"Uyarı: {warning}")
        print(f"Rapor klasörü: {output}")
    return paths
