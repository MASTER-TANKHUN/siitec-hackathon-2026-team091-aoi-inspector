"""OWLv2 + our my_filter as a pipeline model: image (RGB numpy) -> list of kept detections."""
import os, sys, tempfile
from pathlib import Path

from PIL import Image


class OwlFilterModel:
    def __init__(self, prompts_path, script_path, category, official=None):
        here = Path(__file__).resolve().parent
        sys.path.insert(0, str(here.parent / "onsite"))
        import kit                                           # reuse the onsite toolkit's helpers
        self.so = kit.import_official(official)
        self.prompts = kit.parse_prompts(Path(prompts_path).read_text(encoding="utf-8-sig"), list(self.so.CLASS_INFO))
        self.category = category
        self.prompts = {c: p for c, p in self.prompts.items() if self.so.CLASS_INFO[c][0] == category and p}
        if not self.prompts:
            raise ValueError(f"no prompts for category {category!r}")
        self.fn = self.so.load_code(Path(script_path).read_text(encoding="utf-8"), "my_filter")
        import torch
        dev = os.environ.get("SIITEC_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.finder = self.so.Finder(device=dev)
        self.tmp = Path(tempfile.mkdtemp(prefix="owl_"))

    def __call__(self, image):
        h, w = image.shape[:2]
        Image.fromarray(image).save(self.tmp / "frame.jpg", quality=95)
        rec = [{"file": "frame.jpg", "width": w, "height": h, "category": self.category, "boxes": []}]
        emb = self.finder.embed_pictures(self.tmp, rec)
        cands = self.finder.find(emb, rec, self.prompts)[0]
        return self.so.check_detections(self.fn(image, [dict(d, box=list(d["box"])) for d in cands]), "frame")
