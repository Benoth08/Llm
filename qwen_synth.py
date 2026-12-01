"""qwen_synth - données OCR synthétiques par édition d'images réelles avec Qwen-Image-Edit-2511.

Principe : on part d'une vraie image annotée (label dans le nom de fichier, ex. ``xxx_id_7012345.png``), on demande
au modèle de remplacer UN caractère du texte (premier, dernier, au hasard ou à une position donnée) par un autre
caractère d'un alphabet choisi, puis on vérifie le résultat avec le modèle vision-langage du pipeline (Qwen2.5-VL) :
l'image n'est gardée que si sa lecture correspond au texte attendu. Le label du fichier généré est le nouveau texte.

Générique : aucun type d'image n'est codé en dur. Le type d'image n'apparaît que dans le champ ``context`` du job
(« a printed industrial label », « a water meter counter »...), et le format de sortie est celui des manifests
d'ocr_training (chemins relatifs, label dans le nom de fichier ``_id_``).

Recollage (``mask``) : le modèle régénère toute l'image (grain, couleurs, et parfois des caractères voisins
réécrits). Par défaut (``auto``), seule la zone qui a réellement changé est recollée dans l'image d'origine, avec un
bord fondu ; tout le reste de l'image reste l'original au pixel près, quel que soit le modèle d'édition.
  auto  zone qui a nettement changé entre l'original et l'édition, cherchée dans la case attendue du caractère
        (texte supposé sur une ligne et sur la largeur de l'image ; avec de grandes marges, préférer box)
  char  case du caractère, en supposant des caractères régulièrement espacés sur toute la largeur (compteurs)
  box   case fixe ``mask_box`` = [x0, y0, x1, y1] en fractions de la largeur et de la hauteur (mise en page fixe)
  none  image éditée entière (sans recollage)
Avec recollage, chaque image est aussi relue sans recollage : ``generation.json`` donne les deux verdicts.

Mémoire GPU (Qwen-Image-Edit-2511 : transformer 20 Md de paramètres + encodeur Qwen2.5-VL 7 Md). Pics mesurés
sur RTX A6000 : NF4 20,6 Go à 1 Mpx, 18,5 Go à 0,26 Mpx ; NF4 + --offload model 11,8 Go à 0,26 Mpx.
  --quant nf4  (défaut) transformer et encodeur en 4 bits NF4 (double quantification, bitsandbytes), sauf la
               modulation du premier bloc du transformer, laissée en bf16 comme dans la recette officielle de Qwen :
               la quantifier aussi donne des images granuleuses et décalées
  --quant fp8  transformer stocké en FP8 et calculé en bf16, encodeur en bf16 (estimation ~40 Go)
  --quant bf16 pleine précision (estimation ~58 Go)
  --offload model       les composants passent sur le GPU à tour de rôle (moins de VRAM, environ 2 fois plus lent)
  --offload sequential  couche par couche (VRAM minimale, très lent)
Taille de travail (--pixels) : 1 Mpx (1048576) donne de meilleures éditions que 0,26 Mpx (défaut, pour les petites
cartes) ; l'image produite est toujours remise à la taille de l'original.
Accélération : LoRA Lightning (8 étapes, sans CFG) par défaut ; ``--no-lightning`` pour 40 étapes avec CFG 4.

Installation (testé avec torch 2.11 cu128, diffusers 0.43, transformers 5.24 ; GPU NVIDIA obligatoire) :
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install diffusers transformers accelerate peft bitsandbytes huggingface_hub
Au premier lancement, environ 54 Go de poids sont téléchargés depuis Hugging Face (modèle + LoRA Lightning) ;
``--model`` et ``--lora-repo`` acceptent aussi des dossiers locaux déjà téléchargés.

Usage :
  python qwen_synth.py --jobs jobs.json                       # plusieurs jeux, modèle chargé une seule fois
  python qwen_synth.py --input-dir imgs --output-dir out --n 200 --position first --alphabet 123456789 \\
                       --context "a printed industrial label"
"""
import argparse
import gc
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

MODEL = "Qwen/Qwen-Image-Edit-2511"
LORA_REPO = "lightx2v/Qwen-Image-Edit-2511-Lightning"
LORA_FILE = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
            "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth"]
PROMPT = ('This is a close-up of {context}. The text in the image reads "{old_text}". Replace only the {ordinal} '
          'character from the left ("{old}") with "{new}", so that the text reads "{new_text}". Keep every other '
          'character, the font, the size, the colors, the lighting and the background exactly the same.')
QUESTION = ("Read the text shown in this image exactly, character by character, from left to right. "
            "Answer with the text only, without spaces or any other words.")
VL_TEMPLATE = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
               "<|vision_start|><|image_pad|><|vision_end|>{q}<|im_end|>\n<|im_start|>assistant\n")
JOB_DEFAULTS = {"input_dir": None, "input_manifest": None, "output_dir": None, "n": None, "position": "random",
                "alphabet": "0123456789", "context": "an image containing a printed identifier",
                "label_regex": r"_id_([^_.]+)", "read_filter": r"[0-9A-Za-z]", "pixels": 262144, "seed": 0,
                "verify": True, "keep_rejected": True, "prompt_template": None, "previews": 12, "budget_s": None,
                "mask": "auto", "mask_box": None, "mask_margin": 0.05, "feather": 0.03}
MASKS = ("auto", "char", "box", "none")


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


# ---------------------------------------------------------------- pipeline
def load_pipeline(model=MODEL, quant="nf4", offload="none", lightning=True, lora_repo=LORA_REPO, lora_file=LORA_FILE):
    from diffusers import QwenImageEditPlusPipeline

    kwargs = {"torch_dtype": torch.bfloat16}
    if quant == "nf4":
        from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig
        from diffusers.quantizers import PipelineQuantizationConfig
        from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig

        nf4 = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
               "bnb_4bit_compute_dtype": torch.bfloat16}
        kwargs["quantization_config"] = PipelineQuantizationConfig(quant_mapping={
            # Recette officielle Qwen : la modulation du premier bloc reste en bf16 ; la quantifier aussi donne
            # des images granuleuses et décalées.
            "transformer": DiffusersBitsAndBytesConfig(**nf4, llm_int8_skip_modules=["transformer_blocks.0.img_mod"]),
            "text_encoder": TransformersBitsAndBytesConfig(**nf4)})
    elif quant == "fp8":
        from diffusers import QwenImageTransformer2DModel

        transformer = QwenImageTransformer2DModel.from_pretrained(model, subfolder="transformer",
                                                                  torch_dtype=torch.bfloat16, device_map="cuda")
        transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
        kwargs["transformer"] = transformer
    elif quant != "bf16":
        raise ValueError(f"quant inconnu : {quant}")
    pipe = QwenImageEditPlusPipeline.from_pretrained(model, **kwargs)

    if lightning:
        from diffusers import FlowMatchEulerDiscreteScheduler

        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config({  # réglages publiés avec Qwen-Image-Lightning
            "base_image_seq_len": 256, "base_shift": math.log(3), "invert_sigmas": False, "max_image_seq_len": 8192,
            "max_shift": math.log(3), "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
            "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
            "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False})
        pipe.load_lora_weights(lora_repo, weight_name=lora_file)

    if offload == "model":
        pipe.enable_model_cpu_offload()
    elif offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif quant == "fp8":
        pipe.text_encoder.to("cuda"); pipe.vae.to("cuda")
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def output_size(width, height, pixels):
    ratio = width / height
    w = math.sqrt(pixels * ratio); h = w / ratio
    return max(16, int(round(w / 16)) * 16), max(16, int(round(h / 16)) * 16)


@torch.no_grad()
def edit(pipe, image, prompt, size, steps, cfg, seed):
    w, h = size
    out = pipe(image=[image.resize((w, h), Image.LANCZOS)], prompt=prompt, negative_prompt=" " if cfg > 1 else None,
               true_cfg_scale=cfg, height=h, width=w, num_inference_steps=steps,
               generator=torch.Generator("cpu").manual_seed(seed)).images[0]
    return out


@torch.no_grad()
def read_text(pipe, image, read_filter):
    img = image.convert("RGB")
    w, h = output_size(*img.size, 262144)
    inputs = pipe.processor(text=[VL_TEMPLATE.format(q=QUESTION)], images=[img.resize((w, h), Image.LANCZOS)],
                            return_tensors="pt").to("cuda")
    hook = getattr(pipe.text_encoder, "_hf_hook", None)
    if hook is not None:  # --offload : generate() ne passe pas par le crochet qui remonte l'encodeur sur le GPU
        hook.pre_forward(pipe.text_encoder)
    out = pipe.text_encoder.generate(**inputs, max_new_tokens=48, do_sample=False)
    raw = pipe.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return "".join(re.findall(read_filter, raw))


# ---------------------------------------------------------------- recollage
def harmonize(edited, original):
    """Aligne moyenne et écart-type de chaque canal de l'édition sur l'original (dérive globale de couleur)."""
    e = np.asarray(edited, dtype=np.float32)
    o = np.asarray(original, dtype=np.float32)
    e = (e - e.mean((0, 1))) * (o.std((0, 1)) + 1e-3) / (e.std((0, 1)) + 1e-3) + o.mean((0, 1))
    return Image.fromarray(np.clip(e + 0.5, 0, 255).astype(np.uint8))


def change_box(original, edited, pos, length, margin):
    """Zone du caractère modifié : pixels nettement plus modifiés que le reste de l'image (différence lissée,
    au-dessus de la médiane de toute l'image), cherchés dans la case attendue du caractère élargie d'un quart de
    case de chaque côté (texte supposé sur une ligne, sur la largeur de l'image). Couvre à la fois l'ancien
    caractère qui disparaît et le nouveau. None si rien n'a nettement changé."""
    w, h = original.size
    blur = ImageFilter.GaussianBlur(max(1.0, 0.02 * h))
    diff = np.abs(np.asarray(original.filter(blur), dtype=np.float32)
                  - np.asarray(edited.filter(blur), dtype=np.float32)).max(axis=2)
    slot = w / length
    wx0, wx1 = max(0, math.floor((pos - 0.25) * slot)), min(w, math.ceil((pos + 1.25) * slot))
    window, floor = diff[:, wx0:wx1], float(np.median(diff))
    if window.max() - floor < 12:
        return None
    strong = window > floor + 0.3 * (window.max() - floor)
    columns = np.flatnonzero(strong.sum(axis=0) >= max(2, 0.05 * h))
    rows = np.flatnonzero(strong.sum(axis=1) >= 2)
    if not len(columns) or not len(rows):
        return None
    m = round(margin * h)
    return (max(0, wx0 + int(columns[0]) - m), max(0, int(rows[0]) - m),
            min(w, wx0 + int(columns[-1]) + 1 + m), min(h, int(rows[-1]) + 1 + m))


def mask_box(job, original, edited, pos, length):
    """Zone à recoller, en pixels de l'image d'origine (x0, y0, x1, y1, bornes hautes exclues)."""
    w, h = original.size
    if job["mask"] == "auto":
        return change_box(original, edited, pos, length, job["mask_margin"])
    if job["mask"] == "char":
        step, m = w / length, job["mask_margin"] * h
        return max(0, math.floor(pos * step - m)), 0, min(w, math.ceil((pos + 1) * step + m)), h
    x0, y0, x1, y1 = job["mask_box"]
    return round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)


def paste(original, edited, box, feather):
    """Recolle la zone ``box`` de l'édition dans l'original, avec un bord fondu de ``feather`` × hauteur."""
    mask = Image.new("L", original.size, 0)
    ImageDraw.Draw(mask).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=255)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather * original.height))
    return Image.composite(edited, original, mask)


def preview(original, raw, final, box, width=768):
    """Planche verticale : original / édition brute (zone recollée en rouge) / image gardée."""
    h = round(width * original.height / original.width)
    rows = [im.resize((width, h), Image.LANCZOS) for im in (original, raw, final)]
    if box:
        sx, sy = width / original.width, h / original.height
        ImageDraw.Draw(rows[1]).rectangle((box[0] * sx, box[1] * sy, box[2] * sx - 1, box[3] * sy - 1),
                                          outline=(255, 0, 0), width=2)
    sheet = Image.new("RGB", (width, 3 * h + 8), "white")
    for i, row in enumerate(rows):
        sheet.paste(row, (0, i * (h + 4)))
    return sheet


# ---------------------------------------------------------------- jobs
def list_inputs(job):
    if job["input_manifest"]:
        manifest = Path(job["input_manifest"])
        files = [(manifest.parent / line.strip()).resolve() for line in manifest.read_text().splitlines() if line.strip()]
    else:
        files = sorted(p for p in Path(job["input_dir"]).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    pattern = re.compile(job["label_regex"])
    labelled = [(f, m.group(1)) for f in files if (m := pattern.search(f.name))]
    if not labelled:
        raise ValueError(f"aucune image avec un label reconnu par {job['label_regex']!r}")
    return labelled


def plan(job, labelled):
    rng = random.Random(job["seed"])
    n = job["n"] or len(labelled)
    order = rng.sample(labelled, len(labelled))
    tasks = []
    for k in range(n):
        path, label = order[k % len(order)]
        pos = {"first": 0, "last": len(label) - 1}.get(job["position"])
        if pos is None:
            pos = rng.randrange(len(label)) if job["position"] == "random" else int(job["position"])
        if pos >= len(label):
            continue
        choices = [c for c in job["alphabet"] if c != label[pos]]
        if not choices:
            continue
        new = rng.choice(choices)
        tasks.append((path, label, pos, new, job["seed"] * 100000 + k))
    return tasks


def run_job(pipe, job, steps, cfg):
    job = {**JOB_DEFAULTS, **job}
    if job["mask"] not in MASKS:
        raise ValueError(f"mask inconnu : {job['mask']} (choix : {', '.join(MASKS)})")
    if job["mask"] == "box" and not job["mask_box"]:
        raise ValueError("mask 'box' : indiquer mask_box = [x0, y0, x1, y1] en fractions de l'image")
    out_dir = Path(job["output_dir"])
    for sub in ("images", "rejected", "preview"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    tasks = plan(job, list_inputs(job))
    template = job["prompt_template"] or PROMPT
    records, kept_paths = [], []
    log(f"job {job.get('name', out_dir.name)} : {len(tasks)} éditions")
    start = time.time()
    for k, (path, label, pos, new, seed) in enumerate(tasks):
        if job["budget_s"] and time.time() - start > job["budget_s"]:
            log(f"budget de temps atteint après {k} éditions"); break
        new_label = label[:pos] + new + label[pos + 1:]
        image = Image.open(path).convert("RGB")
        prompt = template.format(context=job["context"], old_text=label, new_text=new_label, old=label[pos], new=new,
                                 ordinal=ORDINALS[pos] if pos < len(ORDINALS) else f"{pos + 1}th", position=pos + 1)
        t = time.time()
        edited = edit(pipe, image, prompt, output_size(*image.size, job["pixels"]), steps, cfg, seed)
        seconds = time.time() - t
        record = {"source": str(path), "label": label, "position": pos, "old": label[pos], "new": new,
                  "new_label": new_label, "seconds": round(seconds, 1)}
        final, box = edited.resize(image.size, Image.LANCZOS), None
        if job["mask"] != "none":
            final = harmonize(final, image)
            box = mask_box(job, image, final, pos, len(label))
            final = paste(image, final, box, job["feather"]) if box else image.copy()
            record["mask_box"] = box
        kept = True
        if job["verify"]:
            read_orig = read_text(pipe, image, job["read_filter"])
            read_edit = read_text(pipe, final, job["read_filter"])
            expected = (read_orig[:pos] + new + read_orig[pos + 1:]) if len(read_orig) == len(label) else new_label
            kept = read_edit in (expected, new_label)
            record.update(read_orig=read_orig, read_edit=read_edit, expected_read=expected)
            if job["mask"] != "none":  # verdict sans recollage, pour comparaison
                record["read_raw"] = read_text(pipe, edited, job["read_filter"])
                record["kept_raw"] = record["read_raw"] in (expected, new_label)
        name = f"{path.stem.split('_id_')[0]}_s{k:05d}_id_{new_label}{path.suffix}"
        record["kept"] = kept
        if kept:
            final.save(out_dir / "images" / name); kept_paths.append(f"images/{name}"); record["file"] = f"images/{name}"
        elif job["keep_rejected"]:
            final.save(out_dir / "rejected" / name); record["file"] = f"rejected/{name}"
        if k < job["previews"]:
            preview(image, edited, final, box).save(out_dir / "preview" / f"{k:03d}_{'ok' if kept else 'rejet'}_{name}")
        records.append(record)
        raw = f", sans recollage {'OK' if record['kept_raw'] else 'non'} (lu {record['read_raw']})" \
            if "kept_raw" in record else ""
        log(f"{k + 1}/{len(tasks)} {label} -> {new_label} {'GARDÉE' if kept else 'rejetée'} "
            f"(lu {record.get('read_edit', '-')}{raw}, {seconds:.1f}s)")
    (out_dir / "synthetic_paths.txt").write_text("\n".join(kept_paths) + ("\n" if kept_paths else ""))
    summary = {"job": job, "kept": len(kept_paths), "total": len(records),
               "kept_without_mask": sum(r["kept_raw"] for r in records) if job["mask"] != "none" and job["verify"]
               else None,
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None,
               "records": records}
    json.dump(summary, open(out_dir / "generation.json", "w"), indent=1, ensure_ascii=False, default=str)
    raw = f" (sans recollage : {summary['kept_without_mask']})" if summary["kept_without_mask"] is not None else ""
    log(f"job terminé : {len(kept_paths)}/{len(records)} images gardées{raw} -> {out_dir / 'synthetic_paths.txt'}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", help="fichier JSON : liste de jobs (mêmes clés que les options ci-dessous)")
    p.add_argument("--input-dir"); p.add_argument("--input-manifest"); p.add_argument("--output-dir")
    p.add_argument("--n", type=int); p.add_argument("--position", default="random")
    p.add_argument("--alphabet", default="0123456789"); p.add_argument("--context", default=JOB_DEFAULTS["context"])
    p.add_argument("--label-regex", default=JOB_DEFAULTS["label_regex"])
    p.add_argument("--read-filter", default=JOB_DEFAULTS["read_filter"])
    p.add_argument("--pixels", type=int, default=JOB_DEFAULTS["pixels"], help="taille de travail (pixels), défaut 0,25 Mpx")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--no-verify", action="store_true")
    p.add_argument("--budget-s", type=float, help="durée maximale du job en secondes")
    p.add_argument("--mask", default=JOB_DEFAULTS["mask"], choices=MASKS, help="recollage (voir ci-dessus)")
    p.add_argument("--mask-box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="case fixe pour --mask box, en fractions de la largeur et de la hauteur")
    p.add_argument("--mask-margin", type=float, default=JOB_DEFAULTS["mask_margin"], help="marge, × hauteur")
    p.add_argument("--feather", type=float, default=JOB_DEFAULTS["feather"], help="bord fondu, × hauteur")
    p.add_argument("--model", default=MODEL); p.add_argument("--quant", default="nf4", choices=["nf4", "fp8", "bf16"])
    p.add_argument("--offload", default="none", choices=["none", "model", "sequential"])
    p.add_argument("--no-lightning", action="store_true"); p.add_argument("--lora-repo", default=LORA_REPO)
    p.add_argument("--lora-file", default=LORA_FILE)
    a = p.parse_args()

    if a.jobs:
        jobs = json.load(open(a.jobs))
    else:
        if not a.output_dir or not (a.input_dir or a.input_manifest):
            p.error("--output-dir et --input-dir (ou --input-manifest) sont requis sans --jobs")
        jobs = [{"input_dir": a.input_dir, "input_manifest": a.input_manifest, "output_dir": a.output_dir, "n": a.n,
                 "position": a.position, "alphabet": a.alphabet, "context": a.context, "label_regex": a.label_regex,
                 "read_filter": a.read_filter, "pixels": a.pixels, "seed": a.seed, "verify": not a.no_verify,
                 "budget_s": a.budget_s, "mask": a.mask, "mask_box": a.mask_box, "mask_margin": a.mask_margin,
                 "feather": a.feather}]
    t0 = time.time()
    pipe = load_pipeline(a.model, a.quant, a.offload, not a.no_lightning, a.lora_repo, a.lora_file)
    log(f"pipeline prêt ({a.quant}, offload {a.offload}) en {time.time() - t0:.0f}s, "
        f"VRAM {torch.cuda.memory_allocated() / 2**30:.1f} Go")
    steps, cfg = (8, 1.0) if not a.no_lightning else (40, 4.0)
    for job in jobs:
        torch.cuda.reset_peak_memory_stats()
        summary = run_job(pipe, job, steps, cfg)
        log(f"pic VRAM du job : {summary['peak_vram_gb']} Go")
        gc.collect()


if __name__ == "__main__":
    main()
