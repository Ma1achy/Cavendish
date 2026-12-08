"""Referee's check of refs.bib against Crossref: every DOI must resolve, and the first author's family name,
the year (issue year or online year) and the start page / volume must agree. Entries with no DOI are listed.
Criterion (written first): a mismatch of title words (Jaccard < 0.5) or of the first author's family name, or
of the volume, is reported; the year may differ by one (online-first)."""
import json, re, sys, pathlib, urllib.request, urllib.parse, urllib.error, time
P = pathlib.Path(__file__).resolve().parents[2] / "papers" / "polyhedral-gravity"
s = (P / "refs.bib").read_text(encoding="utf-8")
chunks = re.split(r"\n(?=@\w+\{)", s)
def field(b, k):
    m = re.search(r"\b%s\s*=\s*" % k, b, flags=re.I)
    if not m: return None
    i = m.end()
    if b[i] == "{":
        d, j = 0, i
        while True:
            d += (b[j] == "{") - (b[j] == "}")
            if d == 0: break
            j += 1
        v = b[i + 1:j]
    else:
        v = re.match(r"[^,}\n]*", b[i:]).group(0)
    return re.sub(r"[{}\s]+", " ", v).strip()
out = []
for c in chunks:
    m = re.match(r"@(\w+)\{(\w+),", c)
    if not m: continue
    key = m.group(2)
    out.append(dict(key=key, type=m.group(1), doi=field(c, "doi"), title=field(c, "title"), author=field(c, "author"),
                    year=field(c, "year"), volume=field(c, "volume"), pages=field(c, "pages"), url=field(c, "url")))
print(len(out), "entries;", sum(1 for e in out if e["doi"]), "with a DOI")
def words(t): return set(re.findall(r"[a-z0-9]{4,}", re.sub(r"\\.|[{}$]", " ", (t or "").lower())))
res = []
for e in out:
    if not e["doi"]:
        res.append((e["key"], "NO DOI", e["type"], e["url"] or "")); continue
    url = "https://api.crossref.org/works/" + urllib.parse.quote(e["doi"])
    try:
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "paper-referee-check/1.0"}), timeout=30) as r:
                    w = json.load(r)["message"]
                break
            except urllib.error.HTTPError as ex:
                if ex.code != 429 or attempt == 5: raise
                time.sleep(5 * (attempt + 1))
    except Exception as ex:
        res.append((e["key"], "UNRESOLVED", e["doi"], str(ex))); continue
    t = (w.get("title") or [""])[0]
    j = len(words(t) & words(e["title"])) / max(1, len(words(t) | words(e["title"])))
    fam = (w.get("author") or [{}])[0].get("family", "")
    bibfam = re.sub(r"[{}\\'\"^`~]", "", (e["author"] or "").split(" and ")[0].split(",")[0]).lower()
    cfam = re.sub(r"[^a-z]", "", fam.lower().replace("ö", "o").replace("é", "e"))
    yr = (w.get("issued", {}).get("date-parts") or [[None]])[0][0]
    flags = []
    if j < 0.5: flags.append("title %.2f: %r" % (j, t))
    if cfam and cfam not in re.sub(r"[^a-z]", "", bibfam): flags.append("author %s vs %s" % (fam, bibfam))
    if yr and e["year"] and abs(int(yr) - int(e["year"])) > 1: flags.append("year %s vs %s" % (yr, e["year"]))
    if e["volume"] and w.get("volume") and e["volume"] != w["volume"]: flags.append("volume %s vs %s" % (w["volume"], e["volume"]))
    res.append((e["key"], "OK" if not flags else "CHECK", e["doi"], "; ".join(flags)))
    time.sleep(1.0)
for r in res: print(*r, sep=" | ")
json.dump(res, open(pathlib.Path(__file__).parent / "refs_check.json", "w"), indent=1)
