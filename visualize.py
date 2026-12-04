from pathlib import Path
from PIL import Image, ImageDraw

out = Path("output")
generated = 0

for i in range(10):
    files = [
        out / f"input_{i}.ppm",
        out / f"gray_{i}.pgm",
        out / f"blur_{i}.pgm",
        out / f"edges_{i}.pgm"
    ]

    if not all(p.exists() for p in files):
        continue

    images = [
        Image.open(p).convert("RGB")
        for p in files
    ]

    w, h = images[0].size

    canvas = Image.new(
        "RGB", (w * 4, h + 35), "white"
    )

    draw = ImageDraw.Draw(canvas)

    labels = [
        "Original RGB",
        "Grayscale",
        "Gaussian Blur",
        "Sobel Edges"
    ]

    for j, image in enumerate(images):
        canvas.paste(image, (j * w, 35))
        draw.text(
            (j * w + 10, 10),
            labels[j],
            fill="black"
        )

    canvas.save(out / f"comparison_{i}.png")
    generated += 1

if generated == 0:
    raise RuntimeError("No processed images found")

print(f"Generated {generated} comparison images.")
