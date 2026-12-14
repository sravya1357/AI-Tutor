import re
from collections import Counter, defaultdict
from math import log1p
from unicodedata import normalize
from functools import lru_cache
from statistics import median
from collections import OrderedDict
from pathlib import Path
import json
from threading import RLock

import pymupdf
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker



class Encoder(Embeddings):
    max_seq_length = 256

    def __init__(self):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        import onnxruntime as ort

        repo = "sentence-transformers/all-MiniLM-L6-v2"
        def asset(filename):
            try:
                return hf_hub_download(repo, filename, local_files_only=True)
            except FileNotFoundError:
                return hf_hub_download(repo, filename)

        self.tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(asset("onnx/model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.document_cache = OrderedDict()
        self.cache_lock = RLock()

    def encode(self, texts):
        vectors = []
        for i in range(0, len(texts), 16):
            batch = self.tokenizer.encode_batch(texts[i:i+16])
            width = max(len(item.ids) for item in batch)
            if width > self.max_seq_length:
                raise ValueError("MiniLM token limit exceeded.")
            ids = np.zeros((len(batch), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, item in enumerate(batch):
                ids[row, :len(item.ids)] = item.ids
                mask[row, :len(item.ids)] = 1
            inputs = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
            hidden = self.session.run(None, inputs)[0]
            # MiniLM uses mean pooling over non-padding tokens.
            pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            vectors.extend(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
        return np.asarray(vectors)

    def embed_documents(self, texts):
        with self.cache_lock:
            return self._embed_documents(texts)

    def _embed_documents(self, texts):
        # SemanticChunker may pass a single very long sentence. Pool its
        # windows so even boundary detection sees the end of that sentence.
        unique = list(dict.fromkeys(texts))
        missing = [text for text in unique if text not in self.document_cache]
        if not missing:
            return [list(self.document_cache[text]) for text in texts]
        groups = [list(self.windows(text)) or [""] for text in missing]
        vectors = self.encode([s for group in groups for s in group])
        result = []
        start = 0
        for group in groups:
            end = start + len(group)
            mean = vectors[start:end].mean(axis=0)
            result.append((mean / max(np.linalg.norm(mean), 1e-12)).tolist())
            start = end
        computed = dict(zip(missing, result))
        answer = [list(self.document_cache[text] if text in self.document_cache else computed[text]) for text in texts]
        for text, vector in computed.items():
            self.document_cache[text] = vector
        while len(self.document_cache) > 256:
            self.document_cache.popitem(last=False)
        return answer

    @lru_cache(maxsize=128)
    def embed_query(self, text):
        return self.embed_documents([text])[0]

    def windows(self, text):
        tokenizer = self.tokenizer
        limit = self.max_seq_length
        while text.strip():
            offsets = tokenizer.encode(text, add_special_tokens=False).offsets
            if len(offsets) <= limit - tokenizer.num_special_tokens_to_add(False):
                yield text.strip()
                break
            end = offsets[limit - 4][0]
            # Prefer nearby sentence or word boundaries to splitting a technical term.
            prefix = text[:end]
            boundaries = list(re.finditer(r"(?<=[.!?])\s+|\n+", prefix))
            if boundaries and boundaries[-1].start() >= end * .65:
                end = boundaries[-1].start()
            elif prefix.rfind(" ") > end * .8:
                end = prefix.rfind(" ")
            while end and len(tokenizer.encode(text[:end]).ids) > limit:
                end -= 1
            if not end:
                raise ValueError("Cannot split this text safely.")
            yield text[:end].strip()
            text = text[end:].lstrip()


@lru_cache(maxsize=1)
def encoder():
    return Encoder()


def extract(path):
    pages, lines = [], []
    with pymupdf.open(path) as pdf:
        if not pdf.is_pdf or pdf.needs_pass:
            raise ValueError("Upload an unlocked PDF.")
        outline = {page: (level, title) for level, title, page in reversed(pdf.get_toc())}
        for number, page in enumerate(pdf, 1):
            pages.append(dict(page=number, text=page.get_text()))
            flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
            for block in page.get_text("dict", flags=flags, sort=True)["blocks"]:
                for line in block.get("lines", []):
                    spans = line["spans"]
                    value = "".join(s["text"] for s in spans).replace("\x00", "").strip()
                    if value:
                        lines.append((number, value, max(s["size"] for s in spans)))
    if not lines:
        raise ValueError("No readable text. Scanned PDFs require OCR.")
    body_sizes = [size for _, text, size in lines if len(text) >= 20]
    normal = median(body_sizes or [row[2] for row in lines])
    sections = []
    overview = {}
    previous_page = 0
    for page, value, size in lines:
        first = page != previous_page
        previous_page = page
        title = " ".join(value.split())
        level = 0
        if first and page in outline:
            level, title = outline[page]
        elif len(title) < 115 and not title.endswith((".", ",", ";")):
            if re.match(r"(?i)^(chapter|unit|module|part)\s+(\d+|[ivxlcdm]+)\b", title):
                level = 1 if first else 3
            elif re.match(r"^\d+(\.\d+)+\s|(?i:^section\s+\d+)", title):
                level = 3
            elif re.match(r"(?i)^(definitions?|examples?|algorithm|procedure|proof|exercise|theorem|summary|problems?)\b", title) and (first or title.endswith(":") or size > normal * 1.2):
                level = 4
            elif first and len(title.split()) <= 11 and size >= normal and re.match(r"[^\W\d]|\d+\.\s", title) and "=" not in title:
                level = 2
            elif size >= normal * 1.35 and 4 < len(title) < 75 and title[0].isalpha() and len(title.split()) >= 2:
                level = 2 if sections and page in sections[-1][2] and all(len(x) <= 3 for x in sections[-1][2].get(page, [])) else 4
        if first and re.search(r"(?i)^(motivation|objectives?|why\b.*|.*\bmethod)$", title) and len(sections) > 0 and level != 1:
            level = 4
        if first and re.search(r"=\s*[OΩΘθ𝚯]\s*\(", title) and "notation" in overview:
            level, title = 2, overview["notation"]
        if first and re.search(r"(?i)^(big (oh|o)|omega|theta)\b.*:", title) and "notation" in overview:
            level, title = 2, overview["notation"]
        if re.search(r"(?i)^asymptotic notations?$", title):
            overview["notation"] = title
        if first and re.search(r"(?i)\bsummary$", title):
            level = 4
        if level == 4 and not first and sections and len(" ".join(sections[-1][2].get(page, []))) < 65:
            level = 0
        if level or not sections:
            sections.append((title if level else "Overview", level or 2, defaultdict(list)))
        sections[-1][2][page].append(value)
    return pages, sections


def module_limit(pages):
    for end, limit in [(5, 3), (10, 5), (20, 8), (50, 12), (100, 20)]:
        if pages <= end:
            return limit
    return 30


def heading_key(title):
    title = re.sub(r"(?i)\b(?:cont(?:inued)?|examples?|ex)(?:\b|\d).*$", "", title)
    title = re.sub(r"^\d+[.)]?\s+", "", title)
    return " ".join(tokens(re.sub(r"(?i)\bevaluation$", "analysis", title)))


def organize(sections, model, pages):
    """Keep original section order, reducing module boundaries independently of chunks."""
    titles = [s[0] for s in sections]
    vectors = np.asarray(model.embed_documents(titles))
    roots = []
    keys = []
    chapters = sum(level == 1 for _,level,_ in sections)
    chapter = None
    for i, (title, level, _) in enumerate(sections):
        key = heading_key(title)
        if level == 1:
            chapter = i
        if roots:
            last = roots[-1]
            if level > 2 or (level > 1 and chapters > 1 and chapter is not None):
                continue
            if key and key == keys[-1]:
                continue
            if level != 1 and (not key or (vectors[i] @ vectors[last] > .87 and not re.match(r"^\d+[.)]", title)) or (keys[-1] and key.startswith(keys[-1]+" "))):
                continue
        roots.append(i)
        keys.append(key)

    # Retain the strongest transitions. Explicit chapter starts have priority.
    def priority(pos):
        i, prev = roots[pos], roots[pos-1]
        strength = 1 - float(vectors[i] @ vectors[prev])
        return (sections[i][1] == 1, strength)

    limit = module_limit(pages)
    if len(roots) > limit:
        chosen = sorted(range(1, len(roots)), key=priority, reverse=True)[:limit-1]
        roots = [0] + [roots[j] for j in sorted(chosen)]
    assignments = {}
    seen = {}
    for root, end in zip(roots, roots[1:] + [len(sections)]):
        key = heading_key(titles[root]) or titles[root].casefold()
        module = seen.setdefault(key, (f"m{len(seen)+1}", titles[root]))
        for i in range(root, end):
            assignments[i] = module
    return assignments


def token_windows(text, model, limit=254, overlap=0):
    """Token windows stay within a section and a page, including all special tokens."""
    if not hasattr(model, "tokenizer"):
        yield from model.windows(text)
        return
    limit = min(limit, model.max_seq_length)
    if not 16 <= limit <= model.max_seq_length or not 0 <= overlap < limit // 2:
        raise ValueError("Invalid chunk token limit or overlap.")
    tokenizer = model.tokenizer
    capacity = limit - tokenizer.num_special_tokens_to_add(False)
    while text.strip():
        offsets = tokenizer.encode(text, add_special_tokens=False).offsets
        if len(offsets) <= capacity:
            yield text.strip()
            break
        end = offsets[capacity-1][1]
        prefix = text[:end]
        boundaries = list(re.finditer(r"(?<=[.!?])\s+|\n+", prefix))
        if boundaries and boundaries[-1].start() >= end * .7:
            end = boundaries[-1].start()
        elif prefix.rfind(" ") >= end * .75:
            end = prefix.rfind(" ")
        while len(tokenizer.encode(text[:end]).ids) > limit:
            end -= 1
        part = text[:end].strip()
        yield part
        if overlap:
            old = tokenizer.encode(text[:end], add_special_tokens=False).offsets
            start = old[max(1, len(old)-overlap)][0]
            # Start overlap at a whole word when the tokenizer produced subwords.
            if start and not text[start-1].isspace():
                boundary = text.find(" ",start,end)
                if boundary != -1:
                    start = boundary+1
        else:
            start = end
        text = text[start:].lstrip()


def passages(text, model, splitter, limit=256, overlap=0):
    """Keep short paragraphs intact and restore source whitespace after splitting."""
    windows = list(token_windows(text, model, limit, overlap))
    if len(windows) <= 1:
        yield text
        return
    parts = splitter.split_text(text)
    cursor = 0
    pending = ""
    for part in parts:
        # SemanticChunker replaces sentence separators with single spaces.
        words = part.split()
        if not words:
            continue
        match = re.compile(r"\s+".join(map(re.escape, words))).search(text, cursor)
        if not match:
            break
        end = match.end()
        pending += text[cursor:end]
        cursor = end
        if len(pending.split()) >= 45 and len(text[end:].split()) >= 35:
            yield from token_windows(pending, model, limit, overlap)
            pending = ""
    yield from token_windows(pending + text[cursor:], model, limit, overlap)


def settings():
    path = Path(__file__).with_name("retrieval_config.json")
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def split(sections, model, page_count=None, config=None):
    config = settings() if config is None else config
    count = page_count or max(max(s[2]) for s in sections)
    modules = organize(sections, model, count)
    splitter = SemanticChunker(model, buffer_size=0, breakpoint_threshold_type="percentile",
                               breakpoint_threshold_amount=config.get("semantic_percentile", 95))
    chunks = []
    for section, (title, level, pages) in enumerate(sections):
        module_id, module_title = modules[section]
        for page, lines in pages.items():
            text = "\n".join(lines)
            for part in passages(text, model, splitter, config.get("chunk_tokens", 256),
                                 config.get("chunk_overlap", 0)):
                if part.strip():
                    chunks.append(dict(id=f"c{len(chunks)+1}", page=page, section=section,
                                       module_id=module_id, module_title=module_title,
                                       heading=title, level=level, text=part))
    return chunks


STOP = set("a an the of in on to how what are is do does did for and or which this that with by be it from as at can explain describe why when where who please".split())


def embedding_text(chunk, model):
    text, title = chunk["text"], chunk["heading"]
    if text.casefold().startswith(title.casefold()):
        return text
    enriched = title + "\n" + text
    return enriched if len(list(model.windows(enriched))) == 1 else text


def tokens(value):
    value = normalize("NFKC", value).casefold().translate(str.maketrans("‐‑–−", "----"))
    return [w for w in re.findall(r"\w+(?:[./-]\w+)*(?:\+\+|#)?", value) if w not in STOP]


def terms(value):
    for token in tokens(value):
        yield token
        # Conservative morphology. Preserve technical tokens and short words.
        if token.isalpha() and len(token) > 5:
            if token.endswith("ies"):
                yield token[:-3] + "y"
            elif token.endswith("s") and not token.endswith(("ss", "is", "us")):
                yield token[:-1]
        if re.search(r"[./-]", token):
            yield from (w for w in re.split(r"[./-]", token) if w not in STOP)


def keyword_index(chunks):
    postings = defaultdict(list)
    lengths = []
    for i, c in enumerate(chunks):
        text = c["text"]
        counts = Counter(terms(text))
        # Index frequent keywords, abbreviations and compound terms as extra fields.
        keywords = [w for w, n in counts.most_common() if n > 1 and len(w) > 2][:6]
        keywords += re.findall(r"\b[A-Z][A-Z0-9]{1,}\b", text)
        counts.update(terms(" ".join(dict.fromkeys(keywords))))
        counts.update(list(terms(c["heading"])) * 2)
        counts.update(terms(c["module_title"]))
        lengths.append(sum(counts.values()))
        for word, freq in counts.items():
            postings[word].append((i, freq))
    return dict(version=2, postings=dict(postings), lengths=lengths, average=sum(lengths)/len(lengths) or 1)


def bm25(index, chunks, query):
    # Positive Robertson IDF keeps common terms useful even in tiny documents.
    scores = defaultdict(float)
    lengths = index["lengths"]
    original = set(tokens(query))
    for word in set(terms(query)):
        rows = index["postings"].get(word, [])
        idf = log1p((len(lengths) - len(rows) + .5) / (len(rows) + .5))
        weight = 1 if word in original else .25
        for i, freq in rows:
            norm = .25 + .75 * lengths[i] / index["average"]
            scores[i] += weight * idf * freq * 2.5 / (freq + 1.5 * norm)
    return [(chunks[i]["id"], scores[i]) for i in sorted(scores, key=lambda i: (-scores[i], i))]


@lru_cache(maxsize=512)
def duplicate_features(text):
    return " ".join(text.casefold().split()), frozenset(tokens(text))


def rankings(collection, chunks, index, query, model, k, mode="all",
             fusion="rrf", semantic_weight=.5, where=None):
    eligible = [c for c in chunks if not where or all(c.get(key) == value for key,value in where.items())]
    allowed = {c["id"] for c in eligible}
    count = min(len(eligible), max(20, k))
    if not count:
        return {name: [] for name in ("semantic", "keyword", "hybrid") if mode in ("all",name)}
    by_id = {c["id"]: c for c in chunks}

    def unique(rows):
        seen = set()
        retained = defaultdict(list)
        for key, score in rows:
            if key not in allowed:
                continue
            chunk = by_id[key]
            fingerprint, words = duplicate_features(chunk["text"])
            group = (chunk.get("page"), chunk.get("heading"))
            duplicate = any(
                len(words) >= 12 and len(other_words) >= 12
                and len(words & other_words) / max(1,len(words | other_words)) >= .9
                for other_words in retained[group])
            if fingerprint not in seen and not duplicate:
                seen.add(fingerprint)
                retained[group].append(words)
                yield key, score

    rankings = {}
    if mode != "keyword":
        filters = {}
        if where:
            clauses = [{key: value} for key,value in where.items()]
            filters["where"] = clauses[0] if len(clauses)==1 else {"$and":clauses}
        result = collection.query(query_embeddings=[model.embed_query(query)], n_results=count,
                                  include=["distances"], **filters)
        rankings["semantic"] = list(unique(zip(result["ids"][0], [1-d for d in result["distances"][0]])))
    if mode != "semantic":
        rankings["keyword"] = list(unique(bm25(index, chunks, query)))[:count]
    if mode in ("hybrid", "all"):
        fused = defaultdict(float)
        if fusion not in ("rrf", "weighted_rrf", "score"):
            raise ValueError("Unknown fusion method.")
        for name, rows in rankings.items():
            weight = .5 if fusion == "rrf" else semantic_weight if name=="semantic" else 1-semantic_weight
            lo = min((score for _,score in rows), default=0)
            hi = max((score for _,score in rows), default=0)
            for rank, (key, _) in enumerate(rows, 1):
                if fusion == "score":
                    value = 1 if hi == lo else (rows[rank-1][1]-lo)/(hi-lo)
                    fused[key] += weight * value
                else:
                    fused[key] += (1 if fusion=="rrf" else weight) / (60 + rank)
        rankings["hybrid"] = list(unique(sorted(fused.items(), key=lambda row: -row[1])))
    return {name: [dict(by_id[key], score=round(score, 6)) for key, score in rows[:k]]
            for name, rows in rankings.items() if mode in ("all", name)}


def context(chunks, hits):
    """Add neighbors to short or incomplete hits, keeping their own citation IDs."""
    positions = {c["id"]: i for i, c in enumerate(chunks)}
    result = list(hits)
    seen = {" ".join(c["text"].lower().split()) for c in hits}
    for hit in hits:
        i = positions[hit["id"]]
        for j in (i-1, i+1):
            if not 0 <= j < len(chunks) or len(result) >= min(10, len(hits)+2):
                continue
            other = chunks[j]
            if other["module_id"] != hit["module_id"]:
                continue
            short = len(hit["text"].split()) < 32
            same = other["section"] == hit["section"]
            fingerprint = " ".join(other["text"].lower().split())
            if (short or same) and fingerprint not in seen:
                result.append(dict(other, adjacent_to=hit["id"]))
                seen.add(fingerprint)
    return result



def tutor_context(chunks, hits, previous=(), overview=False):
    """Retain follow-up evidence and sample across the PDF for overviews."""
    by_id = {c["id"]: c for c in chunks}
    retained = [by_id[key] for key in previous if key in by_id][:4]
    if overview and chunks:
        count = min(10, len(chunks))
        selected = [chunks[round(i*(len(chunks)-1)/max(1,count-1))] for i in range(count)]
    else:
        selected = hits[:4] + retained + hits[4:]
    unique, seen = [], set()
    for chunk in selected:
        if chunk["id"] not in seen:
            unique.append(chunk)
            seen.add(chunk["id"])
        if len(unique) == 10:
            break
    return context(chunks, unique)
