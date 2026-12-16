"""Presentation-specific teaching content and local, source-backed illustrations.

Formatting/extraction only: no new retrieval index, network request or LLM call.
The original explanation remains in notes; visual labels are extracted from it.
"""
import hashlib
import json
import re
from pathlib import Path

STOP = set("a an the and or of to in on at by for with from as is are was were be been being this that these those it its their they them through into using can may will would should could also such which what how each than then about does do not only".split())


def words(text):
    return {w for w in re.findall(r"[a-zA-Z][a-zA-Z-]+", text.lower()) if w not in STOP and len(w) > 2}


def clean(text):
    return re.sub(r"\s+", " ", text.replace("**", "").replace("`", "")).strip()


def phrases(text, count=5):
    """Exact source phrases, never generated claims or an invented process."""
    fragments, current = [], []
    for token in re.findall(r"[\w-]+|[^\w\s]", clean(text), re.UNICODE):
        if token.lower() in STOP or not re.search(r"\w", token):
            if current:
                fragments.append(" ".join(current)); current = []
        else:
            current.append(token)
            if len(current) == 4:
                fragments.append(" ".join(current)); current = []
    if current:
        fragments.append(" ".join(current))
    unique = list(dict.fromkeys(f for f in fragments if len(f) > 3))
    # Prefer substantive phrases, keeping their original reading order.
    selected = sorted(range(len(unique)), key=lambda n: (-len(unique[n].split()), n))[:count]
    return [unique[n] for n in sorted(selected)]


def point(block, number):
    raw = block["text"]
    text = clean(raw)
    if block["kind"] == "code":
        return dict(term="Implementation", detail=raw, kind="code", evidence=raw)
    if block["kind"] == "formula":
        return dict(term="Formula", detail=raw, kind="formula", evidence=raw)
    conditional = bool(re.match(r"(?i)^(with|without|when|if|unless|although|before|after)\b", text))
    match = re.match(r"^(.{2,70}?)\s+(is|are|uses?|follows?|represents?|provides?|reduces?|updates?|creates?|delivers?|supports?|produces?|shortens?|compares?|attaches?|balances?|locates?|connects?|stores?|encodes?|works?|has|have|allows?|enables?)\b\s*(.*)", text, re.I)
    term, detail = "Key idea " + str(number + 1), text
    if conditional:
        term = "Condition and result"
    elif match:
        subject, verb, rest = match.groups()
        if subject.lower() not in {"it", "this", "they", "this is"} and len(subject.split()) <= 7:
            term = re.sub(r"(?i)^the\s+", "", subject)
            detail = (rest if verb.lower() in {"is", "are"} else verb + " " + rest).strip()
        else:
            term = "Purpose" if re.search(r"(?i)designed|used|allows|enables", text) else "How it works"
            detail = re.sub(r"(?i)^(it|this|they)\s+(?:is|are)\s+(?:designed\s+to\s+)?", "", text)
    # Preserve conditions, negation, numbers and complexity claims verbatim.
    critical = conditional or bool(re.search(r"\b(?:not|only|except|amortized)\b|\d|[OΘΩ]\(", text, re.I))
    if len(detail.split()) > 28 and not critical:
        details = phrases(detail, 5)
        if details:
            detail = " • ".join(details)
    if term.startswith("Key idea"):
        candidates = phrases(text, 1)
        if candidates:
            term = candidates[0]
    return dict(term=term[:1].upper() + term[1:], detail=detail, kind="condition" if conditional else "concept", evidence=raw)


def pdf_figures(root, pages):
    """Caption-guided figure crops, never whole-page screenshots."""
    if root is None or not (Path(root) / "source.pdf").exists():
        return []
    import pymupdf
    root = Path(root)
    source = root / "source.pdf"
    stat = source.stat()
    folder = root / "media" / "illustrations"
    index_file = folder / "figures-v2.json"
    try:
        index = json.loads(index_file.read_text(encoding="utf8"))
    except (OSError, ValueError):
        index = {}
    stamp = [stat.st_size, stat.st_mtime_ns]
    if not isinstance(index, dict) or index.get("source") != stamp or not isinstance(index.get("pages"), dict):
        index = dict(source=stamp, pages={})
    changed = False
    try:
        with pymupdf.open(source) as document:
            for page_number in sorted(set(pages)):
                key = str(page_number)
                cached = index["pages"].get(key)
                if isinstance(cached, list) and all(isinstance(x, dict) and re.fullmatch(r"[a-f0-9]{64}\.png", x.get("asset", "")) and (folder / x["asset"]).is_file() for x in cached):
                    continue
                if not 1 <= page_number <= len(document):
                    continue
                page = document[page_number - 1]
                blocks = [b for b in page.get_text("blocks") if len(b) > 4 and isinstance(b[4], str)]
                candidates = []
                for caption in blocks:
                    if not re.match(r"\s*(?:Fig\.?|Figure)\s*\d", caption[4], re.I):
                        continue
                    top = 36.
                    for previous in blocks:
                        if (previous[3] < caption[1] - 12 and len(previous[4].split()) >= 14
                            and previous[2] - previous[0] > page.rect.width * .5
                            and not re.match(r"\s*(Fig\.?|Figure)\b", previous[4], re.I)):
                            top = max(top, previous[3] + 8)
                    region = pymupdf.Rect(36, top, page.rect.width - 36, caption[1] - 4)
                    if region.height < 90 or region.width < 100 or region.height > page.rect.height * .78:
                        continue
                    # Only a figure region immediately above its caption.
                    scale = min(1.5, 1024 / max(region.width, region.height))
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=region, alpha=False)
                    # Some PDFs contain a grey missing-image placeholder, not a figure.
                    samples = pix.samples
                    pixels = [samples[n:n+3] for n in range(0, len(samples)-2, max(3, (pix.width*pix.height//12000)*3))]
                    grey = sum(1 for rgb in pixels if max(rgb)-min(rgb) < 3 and 232 <= rgb[0] <= 246)
                    dark = sum(1 for rgb in pixels if min(rgb) < 100)
                    if pixels and grey / len(pixels) > .65 and dark / len(pixels) < .015:
                        continue
                    data = pix.tobytes("png")
                    asset = hashlib.sha256(data).hexdigest() + ".png"
                    folder.mkdir(parents=True, exist_ok=True)
                    if not (folder / asset).exists():
                        temporary = folder / (asset + ".tmp")
                        temporary.write_bytes(data); temporary.replace(folder / asset)
                    full_caption = clean(caption[4])
                    label = re.sub(r"(?i)^\s*(?:Fig\.?|Figure)\s*[\d.]+\s*", "", full_caption)
                    label = re.split(r"(?i)\b(?:Adapted from|Reprinted|Copyright|From\s+\w+\s+Co\.)|©", label)[0].strip()
                    candidates.append(dict(kind="pdf", title=label or "Source illustration", caption=full_caption,
                                           page=page_number, asset=asset, width=pix.width, height=pix.height, nodes=[]))
                index["pages"][key] = candidates
                changed = True
    except (OSError, RuntimeError):
        return []
    if changed:
        folder.mkdir(parents=True, exist_ok=True)
        temporary = index_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(index, ensure_ascii=False), encoding="utf8"); temporary.replace(index_file)
    return [x for page in pages for x in index["pages"].get(str(page), [])]


def illustration(slide, points, figures):
    text = " ".join(p["evidence"] for p in points)
    context = words(slide["title"] + " " + text)
    pages = {s.get("page") for s in slide["sources"]}
    ranked = []
    for figure in figures:
        if figure["page"] not in pages:
            continue
        terms = words(figure["title"])
        overlap = context & terms
        if len(overlap) >= 2:
            ranked.append((len(overlap) / max(1, len(terms)), figure))
    if ranked:
        return max(ranked, key=lambda x: x[0])[1]
    if slide.get("diagram") and all(label in text for label in slide["diagram"]):
        return dict(kind="process", title="Follow the steps", caption="Sequence stated in the lesson", nodes=slide["diagram"])
    lower = (slide["notes"] + " " + text).lower()
    if ("path compression" in lower and "parent" in lower and "root" in lower
        and re.search(r"compression[^.!?]{0,220}(?:redirect|point.{0,35}(?:direct|root)|visited nodes)", lower)):
        return dict(kind="union_find", title="Path compression", caption="Illustrative example: shorter parent paths after Find(A)", nodes=["A", "B", "C", "R"])
    labels = list(dict.fromkeys(p["term"] for p in points if p["kind"] != "code"))[:4]
    return dict(kind="concept_map", title="Concepts at a glance", caption="Key ideas from this section", nodes=labels)


def visual_deck(deck, root=None):
    pages = {s.get("page") for slide in deck["slides"] for s in slide["sources"] if isinstance(s.get("page"), int)}
    figures = pdf_figures(root, pages)
    result = []
    for original in deck["slides"]:
        points = [point(block, n) for n, block in enumerate(original["blocks"])]
        groups = [points[n:n+4] for n in range(0, len(points), 4)]
        if len(groups) > 1 and len(groups[-1]) == 1:
            groups[-1].insert(0, groups[-2].pop())
        offset = 0
        for group in groups:
            count = len(group)
            slide = dict(original, blocks=original["blocks"][offset:offset+count], points=group,
                         notes="\n\n".join(p["evidence"] for p in group), layout="visual")
            offset += count
            slide["illustration"] = illustration(slide, group, figures)
            if slide["illustration"]["kind"] == "pdf":
                label = slide["illustration"]["title"]
                if len(label) <= 90:
                    slide["title"] = label
            result.append(slide)
    return dict(deck, slides=result)


def draw_pptx_illustration(slide, visual, left, top, width, height, asset_root=None):
    """Native PowerPoint shapes or the exact local PDF figure, no image API."""
    from pptx.util import Inches, Pt
    from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
    from pptx.enum.text import PP_ALIGN
    from pptx.dml.color import RGBColor
    kind = visual["kind"]
    if kind == "pdf" and asset_root:
        file = Path(asset_root) / visual["asset"]
        if file.exists():
            ratio = min(width / visual["width"], height / visual["height"])
            w, h = visual["width"] * ratio, visual["height"] * ratio
            slide.shapes.add_picture(str(file), Inches(left+(width-w)/2), Inches(top+(height-h)/2), width=Inches(w), height=Inches(h))
            return
    def box(x, y, w, h, label, root=False):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid(); shape.fill.fore_color.rgb = RGBColor.from_string("176452" if root else "EAF4EF")
        shape.line.color.rgb = RGBColor.from_string("83B19E")
        shape.text_frame.word_wrap = True; shape.text_frame.text = label
        p = shape.text_frame.paragraphs[0]; p.font.size = Pt(15); p.font.color.rgb = RGBColor.from_string("FFFFFF" if root else "164C43"); p.alignment = PP_ALIGN.CENTER
    def edge(a, b):
        line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(a[0]), Inches(a[1]), Inches(b[0]), Inches(b[1]))
        line.line.color.rgb = RGBColor.from_string("83B19E")
    if kind == "union_find":
        for side, label in enumerate(("Before", "After")):
            x = left + side * width/2
            title = slide.shapes.add_textbox(Inches(x), Inches(top), Inches(width/2), Inches(.4))
            title.text_frame.text = label
            positions = [(x+.2, top+.7+n*.65) for n in range(4)] if side == 0 else [(x+.2, top+.7), (x+1.2, top+1.5), (x+.2, top+2.3), (x+1.2, top+3.1)]
            for n in range(3):
                target = n+1 if side == 0 else 3
                edge((positions[n][0]+.35, positions[n][1]+.2), (positions[target][0]+.35, positions[target][1]+.2))
            for n, (x0, y0) in enumerate(positions):
                box(x0, y0, .7, .4, ["A", "B", "C", "R"][n], n == 3)
        return
    nodes = visual.get("nodes", [])
    for n, label in enumerate(nodes):
        y = top + n * min(.9, height/max(1, len(nodes)))
        if n:
            edge((left+width/2, y-.28), (left+width/2, y))
        box(left+.15, y, width-.3, .6, label, n == 0)
