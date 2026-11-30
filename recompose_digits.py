"""recompose_digits - données OCR synthétiques par recomposition de caractères (OpenCV + numpy, sans modèle génératif).

Principe : sur une vraie image annotée (label dans le nom de fichier, ex. ``xxx_id_7012345.png``), on remplace UN
caractère par un autre et/ou on ajoute des caractères à la fin (numéro qui s'allonge), avec de vrais caractères
découpés dans les images du jeu :
  1. segmentation : plusieurs binarisations (Otsu, adaptative ; texte foncé ou clair), composantes connexes alignées
     sur une ligne, morceaux d'un même caractère fusionnés, caractères collés coupés. Une image n'est retenue que si
     l'on y trouve exactement autant de caractères que dans son label ;
  2. contrôle par le jeu lui-même : chaque caractère découpé doit ressembler aux caractères de même valeur des autres
     images (plus proches voisins). Une segmentation fausse (cadres, demi-caractères) ne passe pas ce contrôle ;
  3. donneur : le caractère voulu est pris dans la même image s'il y figure (même police, même éclairage), sinon dans
     l'image du jeu dont les caractères ressemblent le plus à ceux de l'image cible (même polarité, couleurs proches) ;
  4. remplacement : l'ancien caractère est effacé (inpainting : le fond est reconstitué à partir des pixels voisins),
     le nouveau est mis à la hauteur des autres, reçoit les couleurs de texte et de fond de l'ancien, puis son encre
     est fondue sur le fond reconstitué (bords adoucis). Hors de la zone de l'ancien caractère, l'image est intacte ;
  5. ajout en fin (``--append``) : l'image est élargie d'autant de cases que de caractères ajoutés (copies de la case
     du dernier caractère, texte effacé, raccords fondus), puis de vrais caractères y sont fondus de la même façon ;
  6. vérification : chaque caractère collé doit être reconnu comme le bon caractère par les plus proches voisins
     (``--keep-rejected`` enregistre les refus pour les regarder ; ``--no-check`` désactive ce contrôle).

Générique : aucune position ni taille codée en dur ; il faut des images d'une ligne de texte (crops OCR), des caractères
qui ne se chevauchent pas, et au moins une vingtaine d'images du même genre pour les contrôles 2 et 6.
Limites : écriture liée, texte courbé, caractères qui se touchent sur toute leur hauteur.
Sortie au format des manifests d'ocr_training : ``images/<nom>_id_<nouveau label>.png``, ``synthetic_paths.txt``.

Usage :
  python recompose_digits.py --input-dir imgs --output-dir out --show-segmentation 40   # vérifier d'abord
  python recompose_digits.py --input-dir imgs --output-dir out --n 200 --position first --alphabet 123456789
  python recompose_digits.py --input-dir imgs --output-dir out --n 200 --position none --append 1-2   # numéros allongés
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FEATURE_SIZE = (12, 16)  # vignette (largeur, hauteur) utilisée pour comparer les caractères
MIN_BANK = 20            # en dessous, pas de contrôle par plus proches voisins


def imread(path):  # chemins non ASCII acceptés (Windows)
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, image):
    cv2.imencode(Path(path).suffix or ".png", image)[1].tofile(str(path))


# ---------------------------------------------------------------- segmentation
def binarizations(gray):
    """Masques candidats (texte = 255) : Otsu et seuil adaptatif, pour du texte foncé puis clair."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    block = max(11, (gray.shape[0] // 2) | 1)
    for dark in (True, False):
        mode = cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY
        yield dark, cv2.threshold(g, 0, 255, mode + cv2.THRESH_OTSU)[1]
        yield dark, cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, block, 8 if dark else -8)


def components(binary, n):
    """Boîtes (x, y, w, h) des composantes plausibles ; morceaux superposés d'un même caractère fusionnés."""
    H, W = binary.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = sorted(tuple(int(v) for v in stats[i, :4]) for i in range(1, count)
                   if stats[i, 3] >= 0.2 * H and stats[i, 4] >= 0.002 * H * W and stats[i, 2] <= 2.5 * W / n)
    merged = []
    for b in boxes:
        if merged:
            m = merged[-1]
            if min(m[0] + m[2], b[0] + b[2]) - max(m[0], b[0]) >= 0.6 * min(m[2], b[2]):
                x0, y0 = min(m[0], b[0]), min(m[1], b[1])
                x1, y1 = max(m[0] + m[2], b[0] + b[2]), max(m[1] + m[3], b[1] + b[3])
                merged[-1] = (x0, y0, x1 - x0, y1 - y0)
                continue
        merged.append(b)
    return [b for b in merged if b[2] >= 0.08 * b[3]]


def cut(box, parts, binary):
    """Coupe ``box`` en ``parts`` caractères aux creux de la projection verticale (boîtes resserrées)."""
    x, y, w, h = box
    columns = binary[y:y + h, x:x + w].sum(axis=0)
    step, cuts = w / parts, [0]
    for j in range(1, parts):
        lo, hi = int(j * step - 0.25 * step), int(j * step + 0.25 * step) + 1
        cuts.append(lo + int(np.argmin(columns[lo:hi])))
    cuts.append(w)
    pieces = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        rows = np.flatnonzero(binary[y:y + h, x + a:x + b].any(axis=1))
        if b > a and len(rows):
            pieces.append((x + a, y + int(rows[0]), b - a, int(rows[-1] - rows[0] + 1)))
    return pieces


def split_wide(group, binary, n):
    """Coupe les composantes trop larges (caractères collés) tant qu'il manque des caractères."""
    height = float(np.median([b[3] for b in group]))
    narrow = [b[2] for b in group if b[2] <= 1.1 * height]
    typical = float(np.median(narrow)) if narrow else 0.6 * height
    group = list(group)
    while len(group) < n:
        widest = max(group, key=lambda b: b[2])
        parts = min(int(round(widest[2] / typical)), n - len(group) + 1)
        pieces = cut(widest, parts, binary) if parts >= 2 else []
        if len(pieces) < 2:
            break
        group.remove(widest)
        group.extend(pieces)
    return sorted(group)


def regularity(group):
    """Irrégularité d'une ligne de caractères (0 = parfaite) ; None si des caractères se chevauchent."""
    h = np.array([b[3] for b in group], dtype=float)
    cy = np.array([b[1] + b[3] / 2 for b in group])
    gaps = np.array([b[0] - (a[0] + a[2]) for a, b in zip(group[:-1], group[1:])], dtype=float)
    if len(gaps) and gaps.min() < -0.1 * h.mean():
        return None
    return h.std() / h.mean() + cy.std() / h.mean() + (gaps.std() / h.mean() if len(gaps) > 1 else 0.0)


def segment(image, n, top=6):
    """Segmentations candidates en ``n`` caractères, de la plus régulière à la moins régulière."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found = {}
    for dark, binary in binarizations(gray):
        comps = components(binary, n)
        for ref in comps:
            group = [b for b in comps if abs(b[3] - ref[3]) <= 0.25 * ref[3]
                     and abs(b[1] + b[3] / 2 - ref[1] - ref[3] / 2) <= 0.35 * ref[3]]
            if len(group) < n:
                group = split_wide(group, binary, n)
            for i in range(len(group) - n + 1):
                window = tuple(group[i:i + n])
                s = regularity(window)
                if s is not None and s < 0.8 and (window not in found or s < found[window]["score"]):
                    found[window] = {"boxes": list(window), "binary": binary, "dark": dark, "score": s}
    return sorted(found.values(), key=lambda c: c["score"])[:top]


def features(image, boxes, dark):
    """Vignette normalisée de chaque caractère : la boîte seule (texte clair), centrée dans une fenêtre de largeur
    au moins 0,75 × hauteur complétée par la couleur du fond. Les voisins et les bords d'étiquette n'entrent pas
    dans la comparaison (sinon, un caractère serait reconnu d'après sa place plutôt que d'après sa forme)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if dark:
        gray = 255 - gray
    out = []
    for x, y, w, h in boxes:
        crop = gray[y:y + h, x:x + w]
        width = max(w, int(round(0.75 * h)))
        canvas = np.full((h, width), np.percentile(crop, 20), np.float32)  # fond : pixels les plus sombres
        canvas[:, (width - w) // 2:(width - w) // 2 + w] = crop
        v = cv2.resize(canvas, FEATURE_SIZE, interpolation=cv2.INTER_AREA).ravel()
        v = v - v.mean()
        out.append(v / (np.linalg.norm(v) + 1e-6))
    return np.array(out, dtype=np.float32)


# ---------------------------------------------------------------- banque de caractères
class Bank:
    """Caractères découpés de toutes les images retenues : servent de référence (contrôles) et de donneurs."""

    def __init__(self, items):
        self.items = items
        self.feats = np.concatenate([it["feats"] for it in items]) if items else np.zeros((0, 1), np.float32)
        self.chars = np.array([c for it in items for c in it["label"]])
        self.owner = np.array([i for i, it in enumerate(items) for _ in it["label"]])

    def predict(self, feats, exclude=(), k=7):
        """Caractère le plus probable pour chaque vignette (somme des similarités des k plus proches voisins)."""
        sims = feats @ self.feats.T
        sims[:, np.isin(self.owner, list(exclude))] = -np.inf
        best = np.argsort(-sims, axis=1)[:, :k]
        out = []
        for row, idx in zip(sims, best):
            votes = defaultdict(float)
            for j in idx:
                if np.isfinite(row[j]):
                    votes[self.chars[j]] += row[j]
            out.append(max(votes, key=votes.get) if votes else None)
        return out

    def agreement(self, item, candidate, exclude):
        predicted = self.predict(candidate["feats"], exclude)
        return float(np.mean([p == c for p, c in zip(predicted, item["label"])]))

    def similarity(self, a, b):
        """Ressemblance des caractères communs (forme) moins l'écart de couleurs : plus haut = plus proche."""
        shared = set(a["label"]) & set(b["label"])
        if not shared:
            return -1.0
        shape = np.mean([max(float(a["feats"][i] @ b["feats"][j])
                             for i, ca in enumerate(a["label"]) if ca == c
                             for j, cb in enumerate(b["label"]) if cb == c) for c in shared])
        color = np.linalg.norm(a["colors"] - b["colors"])
        return float(shape) - 0.002 * float(color)

    def donor(self, target, pos, char, mode, rng):
        """(item, indice du caractère, origine) ou None."""
        def glyphs(item):  # caractères ``char`` de l'image reconnus comme tels par les autres images
            return [q for q, c in enumerate(item["label"]) if c == char and item["verified"][q]]

        if mode in ("same", "both"):
            same = [q for q in glyphs(target) if q != pos]
            if same:
                return target, rng.choice(same), "même image"
        if mode in ("dataset", "both"):
            candidates = [d for d in self.items if d is not target and d["dark"] == target["dark"] and glyphs(d)]
            if candidates:
                d = rng.choice(sorted(candidates, key=lambda d: -self.similarity(target, d))[:3])
                return d, rng.choice(glyphs(d)), d["path"].name
        return None


def glyph_colors(image, binary, box):
    """Couleurs moyennes (BGR) du texte et du fond d'un caractère."""
    x, y, w, h = box
    m = max(1, round(0.1 * h))
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(image.shape[1], x + w + m), min(image.shape[0], y + h + m)
    pixels = image[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    text = binary[y0:y1, x0:x1].ravel() > 0
    if text.sum() < 4 or text.all():
        return None
    bg = pixels[~text].mean(0)
    ink = pixels[text]
    far = np.linalg.norm(ink - bg, axis=1)
    return ink[far >= np.median(far)].mean(0), bg  # texte : moitié des pixels la plus éloignée du fond


def recolor(patch, source, target):
    """Donne au morceau du donneur les couleurs de texte et de fond du caractère remplacé, en gardant sa texture."""
    if source is None or target is None:
        return patch
    (fg_s, bg_s), (fg_t, bg_t) = source, target
    axis = fg_s - bg_s
    norm = float(axis @ axis)
    if norm < 100:  # texte et fond du donneur trop proches pour être séparés
        return patch
    p = patch.reshape(-1, 3).astype(np.float32)
    t = np.clip((p - bg_s) @ axis / norm, -0.3, 1.3)[:, None]
    texture = (p - (bg_s + t * axis)).mean(axis=1, keepdims=True)  # écart au modèle, en luminance seulement
    out = bg_t + t * (fg_t - bg_t) + texture
    return np.clip(out + 0.5, 0, 255).astype(np.uint8).reshape(patch.shape)


def colors(image, boxes, binary):
    """Couleurs moyennes (Lab) du texte et du fond dans les boîtes des caractères."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    inside = np.zeros(binary.shape, bool)
    for x, y, w, h in boxes:
        inside[y:y + h, x:x + w] = True
    text = (binary > 0) & inside
    return np.concatenate([lab[text.ravel()].mean(0), lab[(~text & inside).ravel()].mean(0)])


def select(items, min_agreement):
    """Choisit pour chaque image la segmentation la mieux reconnue par les autres images ; écarte les autres."""
    for it in items:
        for c in it["candidates"]:
            c["feats"] = features(it["image"], c["boxes"], c["dark"])
        it["choice"] = it["candidates"][0]
    if len(items) < MIN_BANK:
        print(f"moins de {MIN_BANK} images : pas de contrôle par plus proches voisins (segmentation à vérifier)")
        return items
    for _ in range(2):  # 2e passage : banque construite avec les segmentations déjà retenues
        bank = Bank([{"label": it["label"], "feats": it["choice"]["feats"]} for it in items])
        for i, it in enumerate(items):
            scored = [(bank.agreement(it, c, {i}), -c["score"], k) for k, c in enumerate(it["candidates"])]
            it["agreement"], _, best = max(scored)
            it["choice"] = it["candidates"][best]
        items = [it for it in items if it["agreement"] >= min_agreement]
    return items


# ---------------------------------------------------------------- remplacement et ajout
def donor_glyph(donor, index, height, colors):
    """Caractère ``index`` du donneur mis à la hauteur ``height`` et aux couleurs ``colors`` (texte, fond) :
    (morceau, alpha de l'encre, centre du caractère dans le morceau, largeur du caractère)."""
    dimg = donor["image"]
    dx, dy, dw, dh = donor["boxes"][index]
    m = max(2, round(0.12 * dh))
    X0, Y0, X1, Y1 = max(0, dx - m), max(0, dy - m), min(dimg.shape[1], dx + dw + m), min(dimg.shape[0], dy + dh + m)
    patch = recolor(dimg[Y0:Y1, X0:X1], glyph_colors(dimg, donor["binary"], (dx, dy, dw, dh)), colors)
    ink = np.zeros(patch.shape[:2], np.uint8)  # seulement l'encre du caractère, pas celle de ses voisins
    ink[dy - Y0:dy - Y0 + dh, dx - X0:dx - X0 + dw] = donor["binary"][dy:dy + dh, dx:dx + dw]
    s = height / dh
    patch = cv2.resize(patch, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    ink = cv2.resize(cv2.dilate(ink, np.ones((3, 3), np.uint8)), patch.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(ink.astype(np.float32) / 255, (0, 0), max(0.6, 0.03 * height))[..., None]
    return patch, alpha, ((dx - X0 + dw / 2) * s, (dy - Y0 + dh / 2) * s), dw * s


def blend(image, patch, alpha, center, glyph_center):
    """Fond l'encre du morceau dans l'image, le centre du caractère placé en ``center`` ; None si hors image."""
    H, W = image.shape[:2]
    tx, ty = round(center[0] - glyph_center[0]), round(center[1] - glyph_center[1])
    a, b = max(-tx, 0), max(-ty, 0)  # partie du morceau qui tombe dans l'image
    c, d = min(patch.shape[1], W - tx), min(patch.shape[0], H - ty)
    if c - a < 3 or d - b < 3:
        return None
    out = image.astype(np.float32)
    region = out[ty + b:ty + d, tx + a:tx + c]
    out[ty + b:ty + d, tx + a:tx + c] = alpha[b:d, a:c] * patch[b:d, a:c] + (1 - alpha[b:d, a:c]) * region
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def erase_glyph(image, binary, box):
    """Efface un caractère : pixels de texte de sa boîte, élargis (anticrénelage), reconstitués par inpainting."""
    x, y, w, h = box
    k = max(1, round(0.1 * h))
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[y:y + h, x:x + w] = binary[y:y + h, x:x + w]
    return cv2.inpaint(image, cv2.dilate(mask, np.ones((2 * k + 1, 2 * k + 1), np.uint8)), 2 * k + 1,
                       cv2.INPAINT_TELEA)


def replace(target, pos, donor, index):
    """(image où le caractère ``pos`` est remplacé par le caractère ``index`` du donneur, boîte du nouveau
    caractère) ou (None, raison)."""
    img, binary, boxes = target["image"], target["binary"], target["boxes"]
    W = img.shape[1]
    x, y, w, h = boxes[pos]
    patch, alpha, glyph_center, new_w = donor_glyph(donor, index, h, glyph_colors(img, binary, boxes[pos]))
    left = boxes[pos - 1][0] + boxes[pos - 1][2] if pos > 0 else 0
    right = boxes[pos + 1][0] if pos + 1 < len(boxes) else W
    if x + w / 2 - new_w / 2 < left - 1 or x + w / 2 + new_w / 2 > right + 1:
        return None, "nouveau caractère trop large pour la place disponible"
    out = blend(erase_glyph(img, binary, boxes[pos]), patch, alpha, (x + w / 2, y + h / 2), glyph_center)
    if out is None:
        return None, "morceau du donneur hors image"
    return out, (int(round(x + w / 2 - new_w / 2)), y, max(1, int(round(new_w))), h)


def _join(left, right, overlap):
    """Accole deux bandes d'image en fondant ``overlap`` colonnes communes."""
    overlap = min(overlap, left.shape[1], right.shape[1])
    if overlap <= 0:
        return np.concatenate([left, right], axis=1)
    w = np.linspace(0, 1, overlap, dtype=np.float32)[None, :, None]
    mid = left[:, -overlap:] * (1 - w) + right[:, :overlap] * w
    return np.concatenate([left[:, :-overlap], np.clip(mid + 0.5, 0, 255).astype(np.uint8), right[:, overlap:]], axis=1)


def nothing_after(target):
    """Vrai si aucun caractère non découpé ne suit le dernier (pas de bloc d'encre aussi haut qu'un caractère)."""
    x, y, w, h = target["boxes"][-1]
    band = target["binary"][y:y + h, x + w + max(1, round(0.15 * w)):]
    tall = band.sum(axis=0) / 255 > 0.4 * h  # colonnes très encrées sur la hauteur du texte
    run = best = 0
    for t in tall:
        run = run + 1 if t else 0
        best = max(best, run)
    return best < 0.3 * w  # un trait de cadre fin passe, un caractère non


def append(image, target, glyphs):
    """Ajoute des caractères après le dernier : l'image est élargie d'autant de cases que de caractères (copies de
    la case du dernier caractère, de largeur égale à l'espacement moyen des caractères, texte effacé, raccords
    fondus), puis l'encre de chaque donneur est fondue au centre de sa case. ``glyphs`` : liste de (donneur,
    indice). Renvoie (image, boîtes des nouveaux caractères) ou (None, raison)."""
    binary, boxes = target["binary"], target["boxes"]
    W = image.shape[1]
    x, y, w, h = boxes[-1]
    pitch = float(np.median(np.diff([b[0] + b[2] / 2 for b in boxes])))
    cx = x + w / 2
    xa, xb = max(0, round(cx - pitch / 2)), round(cx + pitch / 2)
    clean = erase_glyph(erase_glyph(image, binary, boxes[-2]), binary, boxes[-1])
    if xb > W:  # marge droite plus étroite qu'une demi-case : on la prolonge par symétrie (fond seul)
        clean = cv2.copyMakeBorder(clean, 0, 0, 0, xb - W, cv2.BORDER_REFLECT)
    slot = clean[:, xa:xb]
    overlap = max(1, round(0.1 * slot.shape[1]))
    colors = glyph_colors(target["image"], binary, boxes[-1])
    out = image[:, :xb] if xb <= W else np.concatenate([image, clean[:, W:xb]], axis=1)
    starts = []
    for _ in glyphs:
        starts.append(out.shape[1] - overlap)
        out = _join(out, slot, overlap)
    if xb < W:
        out = _join(out, image[:, xb:], overlap)
    new_boxes = []
    for start, (donor, index) in zip(starts, glyphs):
        patch, alpha, glyph_center, new_w = donor_glyph(donor, index, h, colors)
        if new_w > 0.95 * slot.shape[1]:
            return None, "caractère ajouté trop large pour la case"
        center = start + (cx - xa)
        out = blend(out, patch, alpha, (center, y + h / 2), glyph_center)
        if out is None:
            return None, "morceau du donneur hors image"
        new_boxes.append((int(round(center - new_w / 2)), y, max(1, int(round(new_w))), h))
    return out, new_boxes


# ---------------------------------------------------------------- entrée / sortie
def list_inputs(input_dir, manifest, label_regex):
    if manifest:
        m = Path(manifest)
        files = [(m.parent / line.strip()).resolve() for line in m.read_text().splitlines() if line.strip()]
    else:
        files = sorted(p for p in Path(input_dir).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    pattern = re.compile(label_regex)
    return [(f, mt.group(1)) for f in files if (mt := pattern.search(f.name))]


def draw(image, boxes, highlight=None):
    out = image.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), (0, 0, 255) if i == highlight else (0, 200, 0), 1)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir"); p.add_argument("--input-manifest"); p.add_argument("--output-dir", required=True)
    p.add_argument("--n", type=int, help="nombre d'images à produire (défaut : une par image retenue)")
    p.add_argument("--position", default="random",
                   help="caractère remplacé : first, last, random, un indice (0 = premier) ou none (aucun)")
    p.add_argument("--alphabet", default="0123456789", help="caractères de remplacement possibles")
    p.add_argument("--append", default="0", help="caractères ajoutés à la fin : un nombre (1) ou une plage (1-2)")
    p.add_argument("--append-alphabet", default="0123456789", help="caractères ajoutés possibles")
    p.add_argument("--donors", default="both", choices=["both", "same", "dataset"],
                   help="same : même image seulement ; dataset : autres images ; both : même image en priorité")
    p.add_argument("--reference-dir", help="images annotées en plus, qui servent seulement de référence et de "
                                           "donneurs (jamais modifiées) : utile si --input-dir contient peu d'images")
    p.add_argument("--reference-manifest", help="comme --reference-dir, sous forme de manifest")
    p.add_argument("--min-agreement", type=float, default=0.75,
                   help="part minimale des caractères d'une image reconnus par les autres images")
    p.add_argument("--label-regex", default=r"_id_([^_.]+)"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--previews", type=int, default=20, help="planches avant/après enregistrées")
    p.add_argument("--keep-rejected", action="store_true",
                   help="enregistre dans rejected/ les images refusées par le contrôle final (original au-dessus, "
                        "nom : ..._lu<lu>_attendu<attendu>.png), pour les regarder")
    p.add_argument("--no-check", action="store_true",
                   help="désactive le contrôle final des caractères collés : vérifier alors les images à l'œil")
    p.add_argument("--show-segmentation", type=int, metavar="K",
                   help="enregistre seulement la segmentation de K images (retenues et écartées), pour la vérifier")
    a = p.parse_args()
    if not (a.input_dir or a.input_manifest):
        p.error("--input-dir ou --input-manifest requis")
    out_dir = Path(a.output_dir)
    rng = random.Random(a.seed)

    inputs = list_inputs(a.input_dir, a.input_manifest, a.label_regex)
    own = {path for path, _ in inputs}
    references = [(path, label) for path, label in (list_inputs(a.reference_dir, a.reference_manifest, a.label_regex)
                                                    if a.reference_dir or a.reference_manifest else [])
                  if path not in own]
    items = []
    for (path, label), reference in [(x, False) for x in inputs] + [(x, True) for x in references]:
        image = imread(path)
        candidates = segment(image, len(label)) if image is not None else []
        if candidates:
            items.append({"path": path, "label": label, "image": image, "candidates": candidates,
                          "reference": reference})
    segmented = sum(not it["reference"] for it in items)
    items = select(items, a.min_agreement)
    for it in items:
        c = it.pop("choice")
        it.update(boxes=c["boxes"], binary=c["binary"], dark=c["dark"], feats=c["feats"],
                  colors=colors(it["image"], c["boxes"], c["binary"]))
    targets = [i for i, it in enumerate(items) if not it["reference"]]
    print(f"segmentation : {segmented}/{len(inputs)} images découpées en autant de caractères que le label, "
          f"{len(targets)} retenues après contrôle par les autres images"
          + (f" ({len(items) - len(targets)} images de référence retenues)" if references else ""))

    if a.show_segmentation:
        (out_dir / "segmentation").mkdir(parents=True, exist_ok=True)
        kept = {it["path"]: it for it in items}
        for path, label in inputs[:a.show_segmentation]:
            it = kept.get(path)
            image = it["image"] if it else imread(path)
            imwrite(out_dir / "segmentation" / f"{'ok' if it else 'ecarte'}_{path.stem}.png",
                    draw(image, it["boxes"]) if it else image)
        print(f"segmentation enregistrée dans {out_dir / 'segmentation'}")
        return

    for sub in ("images", "preview"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    bank = Bank(items)
    check = len(items) >= MIN_BANK
    for i, it in enumerate(items):  # caractères reconnus par les autres images : seuls utilisables
        height = np.median([b[3] for b in it["boxes"]])
        regular = [abs(b[3] - height) <= 0.15 * height for b in it["boxes"]]
        it["regular"] = regular
        it["verified"] = ([ok and p == c for ok, p, c in zip(regular, bank.predict(it["feats"], {i}), it["label"])]
                          if check else regular)
    lo, _, hi = a.append.partition("-")
    lo, hi = int(lo), int(hi or lo)
    if a.position == "none" and hi == 0:
        p.error("--position none demande --append (au moins 1 caractère ajouté)")
    index_of = {id(it): i for i, it in enumerate(items)}
    order = rng.sample(targets, len(targets))
    records, kept_paths = [], []
    if not order:
        print("aucune image retenue : rien à produire (voir --show-segmentation, ou ajouter --reference-dir)")
    for k in range((a.n or len(order)) if order else 0):
        ti = order[k % len(order)]
        target, label = items[ti], items[ti]["label"]
        record = {"source": str(target["path"]), "label": label}
        result, new_label, checks, reason, origins = target["image"], label, [], None, []
        pos = None if a.position == "none" else {"first": 0, "last": len(label) - 1}.get(a.position)
        if pos is None and a.position != "none":
            pos = rng.randrange(len(label)) if a.position == "random" else int(a.position)
        if pos is not None:  # 1. remplacement d'un caractère
            record["position"] = pos
            choices = [c for c in a.alphabet if c != label[pos]]
            new = rng.choice(choices) if choices else None
            found = bank.donor(target, pos, new, a.donors, rng) if new and target["verified"][pos] else None
            if not target["verified"][pos]:
                reason = "caractère à remplacer non reconnu par les autres images (découpage douteux)"
            elif found is None:
                reason = f"aucun donneur pour {new!r}"
            else:
                donor, index, origin = found
                result, info = replace(target, pos, donor, index)
                if result is None:
                    reason = info
                else:
                    new_label = label[:pos] + new + label[pos + 1:]
                    checks.append((info, new, donor)); origins.append(origin)
            record["new"] = new
        n_add = rng.randint(lo, hi)
        if reason is None and n_add:  # 2. ajout de caractères à la fin
            added = "".join(rng.choice(a.append_alphabet) for _ in range(n_add))
            found = [bank.donor(target, -1, c, a.donors, rng) for c in added]
            if not (target["regular"][-1] and target["regular"][-2]  # leurs boîtes servent de gabarit
                    and (target["verified"][-1] or nothing_after(target))):
                reason = "derniers caractères mal découpés ou caractère non découpé après le dernier"
            elif None in found:
                reason = f"aucun donneur pour un des caractères de {added!r}"
            else:
                result, info = append(result, target, [(d, i) for d, i, _ in found])
                if result is None:
                    reason = info
                else:
                    new_label += added
                    checks += [(box, c, d) for box, c, (d, _, _) in zip(info, added, found)]
                    origins += [o for _, _, o in found]
            record["appended"] = added
        code = None
        if reason is None and check and not a.no_check:  # 3. chaque caractère collé doit être reconnu
            for box, char, donor in checks:
                read = bank.predict(features(result, [box], target["dark"]), {ti, index_of[id(donor)]})[0]
                if read != char:
                    reason = f"caractère collé reconnu comme {str(read)!r} et non {char!r}"
                    code = f"lu{read}_attendu{char}"
                    break
        kept = reason is None and new_label != label
        record.update(new_label=new_label, donors=origins, kept=kept, reason=reason, checked=check and not a.no_check)
        if a.keep_rejected and code:  # planche original / image refusée, pour la regarder
            before = draw(target["image"], target["boxes"], pos)
            width = max(before.shape[1], result.shape[1])
            pad = lambda im: cv2.copyMakeBorder(im, 0, 4, 0, width - im.shape[1], cv2.BORDER_CONSTANT,  # noqa: E731
                                                value=(255, 255, 255))
            (out_dir / "rejected").mkdir(exist_ok=True)
            imwrite(out_dir / "rejected" / f"{target['path'].stem.split('_id_')[0]}_r{k:05d}_{code}.png",
                    np.vstack([pad(before), pad(result)]))
        if kept:
            name = f"{target['path'].stem.split('_id_')[0]}_r{k:05d}_id_{new_label}.png"
            imwrite(out_dir / "images" / name, result)
            kept_paths.append(f"images/{name}"); record["file"] = f"images/{name}"
            if len(kept_paths) <= a.previews:
                before = draw(target["image"], target["boxes"], pos)
                width = max(before.shape[1], result.shape[1])
                pad = lambda im: cv2.copyMakeBorder(im, 0, 4, 0, width - im.shape[1], cv2.BORDER_CONSTANT,
                                                    value=(255, 255, 255))
                imwrite(out_dir / "preview" / f"{k:05d}_{name}", np.vstack([pad(before), pad(result)]))
        records.append(record)

    (out_dir / "synthetic_paths.txt").write_text("\n".join(kept_paths) + ("\n" if kept_paths else ""))
    summary = {"inputs": len(inputs), "segmented": segmented, "retained": len(targets), "kept": len(kept_paths),
               "total": len(records),
               "same_image_donor": sum(o == "même image" for r in records if r.get("kept") for o in r["donors"]),
               "records": records}
    json.dump(summary, open(out_dir / "generation.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(kept_paths)}/{len(records)} images produites ({summary['same_image_donor']} caractères pris dans la "
          f"même image) -> {out_dir / 'synthetic_paths.txt'}")


if __name__ == "__main__":
    main()
