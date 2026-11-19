"""Side-by-side and overlay comparison of a snapshot BMP with the Figma 2x export."""
import sys
from PIL import Image, ImageChops
snap = Image.open(sys.argv[1]).convert("RGB")
ref = Image.open("Frame 60.png").convert("RGB").resize((1386, 1665), Image.LANCZOS)
snap = snap.crop((0, 0, 1386, 1665)) if snap.size != ref.size else snap
side = Image.new("RGB", (ref.width * 2 + 20, ref.height), (255, 0, 255))
side.paste(ref, (0, 0)); side.paste(snap, (ref.width + 20, 0))
out = sys.argv[2]
side.save(out + "-side.png")
diff = ImageChops.difference(ref, snap.resize(ref.size))
Image.blend(ref, snap.resize(ref.size), 0.5).save(out + "-blend.png")
diff.save(out + "-diff.png")
print(snap.size, "mean diff", sum(diff.convert("L").getdata()) / (ref.width * ref.height))
