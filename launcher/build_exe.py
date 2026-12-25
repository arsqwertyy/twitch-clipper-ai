import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
ICON_PATH = ASSETS_DIR / "app_icon.ico"
CS_PATH = ROOT / "launcher" / "TwitchClipperLauncher.cs"
OUT_EXE = ROOT / "TwitchClipperAI.exe"

ICON_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def generate_icon(out_path: Path) -> None:
    """Генерирует чёткую многослойную иконку Twitch Clipper AI (фиолетовый градиент + Play + циановая молния)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    size = 512

    # Градиентный фон (#9146FF -> #4C1D95)
    grad = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = grad.load()
    c1 = (145, 70, 255)
    c2 = (76, 29, 149)
    for y in range(size):
        t_y = y / float(size - 1)
        for x in range(size):
            t = 0.65 * t_y + 0.35 * (x / float(size - 1))
            r = int(round(c1[0] + (c2[0] - c1[0]) * t))
            g = int(round(c1[1] + (c2[1] - c1[1]) * t))
            b = int(round(c1[2] + (c2[2] - c1[2]) * t))
            px[x, y] = (r, g, b, 255)

    # Закруглённая маска плитки
    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    pad = 24
    mdraw.rounded_rectangle([pad, pad, size - pad, size - pad], radius=112, fill=255)

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    img.paste(grad, (0, 0), mask)

    draw = ImageDraw.Draw(img)
    # Тонкая неоновая окантовка
    draw.rounded_rectangle(
        [pad + 6, pad + 6, size - pad - 6, size - pad - 6],
        radius=106,
        outline=(210, 180, 255, 110),
        width=8,
    )

    # Мягкая тень под треугольником Play
    play_shadow = [(192, 160), (192, 368), (368, 264)]
    draw.polygon(play_shadow, fill=(32, 10, 74, 150))

    # Основной белый треугольник Play
    play_pts = [(182, 148), (182, 356), (358, 252)]
    draw.polygon(play_pts, fill=(255, 255, 255, 255))

    # Циановая молния (акцент скорости/клипа) в правом нижнем углу
    bolt_shadow = [(356, 260), (294, 368), (344, 368), (318, 456), (420, 326), (362, 326)]
    draw.polygon(bolt_shadow, fill=(18, 45, 72, 140))
    bolt_pts = [(348, 252), (286, 360), (336, 360), (310, 448), (412, 318), (354, 318)]
    draw.polygon(bolt_pts, fill=(34, 211, 238, 255))

    # Сохраняем .ico со всеми стандартными разрешениями Windows
    base_256 = img.resize((256, 256), Image.Resampling.LANCZOS)
    base_256.save(out_path, format="ICO", sizes=ICON_SIZES)


def find_csc_exe() -> Path:
    candidates = [
        Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
        Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError("Не найден компилятор .NET Framework csc.exe (v4.0.30319).")


def compile_launcher(csc_exe: Path) -> None:
    cmd = [
        str(csc_exe),
        "/nologo",
        "/optimize+",
        "/target:winexe",
        "/platform:anycpu",
        "/codepage:65001",
        "/utf8output",
        "/r:System.Windows.Forms.dll",
        f"/win32icon:{ICON_PATH}",
        f"/out:{OUT_EXE}",
        str(CS_PATH),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        if res.stdout:
            print(res.stdout, file=sys.stderr)
        if res.stderr:
            print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Ошибка компиляции csc.exe (код {res.returncode}).")


def main() -> None:
    generate_icon(ICON_PATH)
    print(f"Icon created: {ICON_PATH} ({ICON_PATH.stat().st_size} bytes)")
    csc_exe = find_csc_exe()
    compile_launcher(csc_exe)
    if not OUT_EXE.exists() or OUT_EXE.stat().st_size <= 0:
        raise RuntimeError(f"Не создан исполняемый файл: {OUT_EXE}")
    print(f"Executable created: {OUT_EXE} ({OUT_EXE.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
