import os
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
#from mtcnn import MTCNN

try:
    from mtcnn import MTCNN              # your fixed mtcnn.py
except ImportError:
    from mtcnn_pytorch import MTCNN
from inceptionResnetV1 import InceptionResnetV1, fixed_image_standardization
 
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
IMAGE_COL_HINTS = ("image", "img", "file", "filename", "path", "photo", "picture")
NAME_COL_HINTS = ("name", "person", "label", "identity", "class")


def _pick_column(columns, requested, hints, fallback_idx):
    lowered = {c.lower(): c for c in columns}
    if requested is not None:
        if requested.lower() in lowered:
            return lowered[requested.lower()]
        raise ValueError(f"Column '{requested}' not found. Available: {list(columns)}")
    for hint in hints:
        for low, orig in lowered.items():
            if hint in low:
                return orig
    return columns[fallback_idx]
 
 
def load_mapping(mapping_path, image_col=None, name_col=None, sheet=0):
    ext = os.path.splitext(mapping_path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(mapping_path, dtype=str)
    else:
        df = pd.read_excel(mapping_path, sheet_name=sheet, dtype=str)
 
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] < 2:
        raise ValueError("Mapping file needs at least two columns (image, name).")
 
    img_c = _pick_column(df.columns, image_col, IMAGE_COL_HINTS, 0)
    name_c = _pick_column(df.columns, name_col, NAME_COL_HINTS, 1)
    if img_c == name_c:
        name_c = next(c for c in df.columns if c != img_c)
    print(f"Mapping columns -> image: '{img_c}', name: '{name_c}' ({len(df)} rows)")
 
    pairs = []
    for fname, person in zip(df[img_c], df[name_c]):
        if pd.isna(fname) or pd.isna(person):
            continue
        fname, person = str(fname).strip(), str(person).strip()
        if fname and person:
            pairs.append((fname, person))
    return pairs
 
 
def build_file_index(images_dir):
    by_name, by_stem = {}, {}
    for f in os.listdir(images_dir):
        stem, ext = os.path.splitext(f)
        if ext.lower() in IMAGE_EXTS:
            by_name[f.lower()] = os.path.join(images_dir, f)
            by_stem.setdefault(stem.lower(), os.path.join(images_dir, f))
    return by_name, by_stem
 
 
def resolve_image_path(images_dir, fname, index):
    by_name, by_stem = index
    direct = os.path.join(images_dir, fname)       # also handles sub-folders
    if os.path.isfile(direct):
        return direct
    key = os.path.basename(fname).lower()
    if key in by_name:
        return by_name[key]
    return by_stem.get(os.path.splitext(key)[0])   # sheet omitted the extension
 
def extract_faces(img_array, boxes, margin=20, image_size=160):
    h, w, _ = img_array.shape
    crops = []
    for box in boxes:
        x1, y1, x2, y2 = box[:4]
        x1 = max(0, int(x1 - margin / 2))
        y1 = max(0, int(y1 - margin / 2))
        x2 = min(w, int(x2 + margin / 2))
        y2 = min(h, int(y2 + margin / 2))
        if x2 <= x1 or y2 <= y1:
            crops.append(np.zeros((image_size, image_size, 3), dtype=np.uint8))
            continue
        crop = img_array[y1:y2, x1:x2]
        crop_img = Image.fromarray(crop).resize((image_size, image_size), Image.BILINEAR)
        crops.append(np.array(crop_img))
    return crops

 
class FaceRecognizerScratch:
    def __init__(self, device=None, distance_threshold=0.9, max_side=1280):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
 
        self.mtcnn = MTCNN(device=self.device)
        self.embedder = InceptionResnetV1().eval().to(self.device)
 
        self.distance_threshold = distance_threshold
        self.max_side = max_side          # downscale huge phone photos for speed
        self.known_names = []
        self.known_embeddings = None      # (K, 512) tensor
        self.known_counts = {}            # name -> number of images enrolled
 
    def load_pretrained(self, pnet=None, rnet=None, onet=None, embedder=None):
        self.mtcnn.load_pretrained(pnet, rnet, onet)
        if embedder:
            #self.embedder.load_state_dict(torch.load(embedder, map_location=self.device))
            #self.embedder.eval()
            weights = torch.load(embedder,map_location=self.device,weights_only=True)
            weights.pop("logits.weight", None)
            weights.pop("logits.bias", None)

            self.embedder.load_state_dict(weights)
            self.embedder.eval()
 
    def _load_image(self, path):
        img = Image.open(path).convert("RGB")
        longest = max(img.size)
        if self.max_side and longest > self.max_side:
            s = self.max_side / longest
            img = img.resize((int(img.width * s), int(img.height * s)), Image.BILINEAR)
        return img
 
    @torch.no_grad()
    def _detect_and_embed(self, pil_img):
        img_array = np.array(pil_img.convert("RGB"))
        boxes, _ = self.mtcnn.detect(pil_img)
        if boxes.shape[0] == 0:
            return None, None
 
        crops = extract_faces(img_array, boxes)
        batch = np.stack(crops).transpose(0, 3, 1, 2).astype(np.float32)
        batch = fixed_image_standardization(torch.from_numpy(batch)).to(self.device)
        return boxes, self.embedder(batch)   # already L2-normalized
 
    def build_gallery_from_excel(self, images_dir, mapping_path,image_col=None, name_col=None, sheet=0):
        pairs = load_mapping(mapping_path, image_col, name_col, sheet)
        index = build_file_index(images_dir)
 
        per_person = {}
        missing, unreadable, no_face = [], [], []
 
        for n, (fname, person) in enumerate(pairs, 1):
            path = resolve_image_path(images_dir, fname, index)
            if path is None:
                missing.append(fname)
                continue
            try:
                img = self._load_image(path)
            except Exception:
                unreadable.append(fname)
                continue
 
            boxes, embs = self._detect_and_embed(img)
            if boxes is None:
                no_face.append(fname)
                continue
 
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            per_person.setdefault(person, []).append(embs[int(np.argmax(areas))])
            print(f"  [{n}/{len(pairs)}] {fname} -> {person}")
 
        names, embeddings, counts = [], [], {}
        for person in sorted(per_person):
            mean = torch.stack(per_person[person]).mean(dim=0)
            embeddings.append(torch.nn.functional.normalize(mean, p=2, dim=0))
            names.append(person)
            counts[person] = len(per_person[person])
 
        self.known_names = names
        self.known_embeddings = torch.stack(embeddings) if embeddings else None
        self.known_counts = counts
 
        print(f"\nEnrolled {len(names)} people from "
              f"{sum(counts.values())}/{len(pairs)} mapped images:")
        for p in names:
            print(f"  {p}: {counts[p]} image(s)")
        if missing:
            print(f"Warning: {len(missing)} file(s) in the sheet not found in "
                  f"{images_dir}: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        if unreadable:
            print(f"Warning: {len(unreadable)} unreadable image(s): {unreadable[:5]}")
        if no_face:
            print(f"Warning: no face detected in {len(no_face)} image(s): "
                  f"{no_face[:5]}{' ...' if len(no_face) > 5 else ''}")
 
    def save_gallery(self, path):
        torch.save({"names": self.known_names,
                    "embeddings": self.known_embeddings.cpu(),
                    "counts": self.known_counts}, path)
        print(f"Gallery saved to {path}")
 
    def load_gallery(self, path):
        data = torch.load(path, map_location="cpu")
        self.known_names = data["names"]
        self.known_embeddings = data["embeddings"]
        self.known_counts = data.get("counts", {})
        print(f"Loaded gallery with {len(self.known_names)} people from {path}")
 
    def recognize(self, image_path, output_path="output_recognition_scratch.jpg"):
        if self.known_embeddings is None:
            raise RuntimeError("Gallery is empty -- build or load a gallery first.")
 
        img = self._load_image(image_path)
        boxes, embeddings = self._detect_and_embed(img)
 
        draw_img = img.copy()
        draw = ImageDraw.Draw(draw_img)
        results = []
 
        if boxes is None:
            print("No faces detected.")
            draw_img.save(output_path)
            return results
 
        dists = torch.cdist(embeddings, self.known_embeddings.to(self.device))  # (N, K)
 
        for i in range(boxes.shape[0]):
            best_idx = torch.argmin(dists[i]).item()
            best_dist = dists[i, best_idx].item()
            name = self.known_names[best_idx] if best_dist < self.distance_threshold else "Unknown"
 
            x1, y1, x2, y2 = [float(v) for v in boxes[i][:4]]
            results.append({"box": [x1, y1, x2, y2], "name": name, "distance": best_dist})
 
            color = "lime" if name != "Unknown" else "red"
            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
            draw.text((x1, max(0, y1 - 15)), f"{name} ({best_dist:.2f})", fill=color)
 
        draw_img.save(output_path)
        print(f"Saved annotated result to {output_path}")
        for r in results:
            print(f"  {r['name']}  (distance={r['distance']:.3f})  box={r['box']}")
        return results
 
 
if __name__ == "__main__":
    images_dir = r"/mnt/c/Users/enggd/Downloads/images/Faces/Faces"
    mapping = r"/mnt/c/Users/enggd/Downloads/images/Dataset.csv"

    image_col = None
    name_col = None
    sheet = 0

    # Query image
    image = "/mnt/c/Users/enggd/Downloads/rock.jpg"

    # Output
    output = "outputs.jpg"

    threshold = 0.9
    max_side = 1280

    save_gallery = "gallery.pt"
    load_gallery = None

    pnet_weights = r"/mnt/c/Users/enggd/code/myenv/Lib/python3.13/site-packages/facenet_pytorch/data/pnet.pt"
    rnet_weights = r"/mnt/c/Users/enggd/code/myenv/Lib/python3.13/site-packages/facenet_pytorch/data/rnet.pt"
    onet_weights = r"/mnt/c/Users/enggd/code/myenv/Lib/python3.13/site-packages/facenet_pytorch/data/onet.pt"
    embedder_weights = r"/mnt/c/Users/enggd/code/myenv/Lib/python3.13/site-packages/facenet_pytorch/data/20180402-114759-vggface2.pt"

    if not load_gallery and not (images_dir and mapping):
        raise ValueError(
            "Provide images_dir and mapping, or load_gallery."
        )


    recognizer = FaceRecognizerScratch(
        distance_threshold=threshold,
        max_side=max_side
    )

    if any([
        pnet_weights,
        rnet_weights,
        onet_weights,
        embedder_weights
    ]):
        recognizer.load_pretrained(
            pnet_weights,
            rnet_weights,
            onet_weights,
            embedder_weights
        )
    else:
        print("WARNING: No pretrained weights loaded.")


    if load_gallery:
        recognizer.load_gallery(load_gallery)

    else:
        print(f"Building gallery from {images_dir} using {mapping} ...")

        recognizer.build_gallery_from_excel(
            images_dir,
            mapping,
            image_col,
            name_col,
            sheet
        )

        if save_gallery and recognizer.known_embeddings is not None:
            recognizer.save_gallery(save_gallery)

    recognizer.recognize(image, output)
