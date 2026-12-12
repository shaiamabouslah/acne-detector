"""Downloads a few CC-licensed face photos from Wikimedia Commons into my_photos with an attribution file."""
import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

OUT = Path(sys.argv[1])
OUT.mkdir(exist_ok=True)
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "skin-demo/1.0 (course project)"}


def call(**p):
    time.sleep(3)
    url = API + "?" + urllib.parse.urlencode({**p, "format": "json"})
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40))


def members(cat, n):
    r = call(action="query", list="categorymembers", cmtitle=cat, cmtype="file", cmlimit=n)
    return [m["title"] for m in r["query"]["categorymembers"]]


def info(title):
    r = call(action="query", titles=title, prop="imageinfo", iiprop="url|extmetadata|size|mime", iiurlwidth=1200)
    p = next(iter(r["query"]["pages"].values()))["imageinfo"][0]
    m = p["extmetadata"]
    return dict(title=title, url=p.get("thumburl") or p["url"], mime=p["mime"], license=m.get("LicenseShortName", {}).get("value", "?"), artist=re.sub("<[^>]+>", "", m.get("Artist", {}).get("value", "?")), page=p["descriptionurl"])


plan = [(c, 10) for c in sys.argv[2:]]
rows, k = [], len(list(OUT.glob('*.jpg')))
for cat, n in plan:
    try:
        titles = members(cat, n)
    except Exception as e:
        print("skip", cat, e)
        continue
    print(cat, "->", len(titles), "files")
    for t in titles:
        if not re.search(r"\.(jpe?g)$", t, re.I):
            continue
        try:
            d = info(t)
        except Exception as e:
            continue
        if not d["license"].upper().startswith(("CC", "PUBLIC")):
            continue
        k += 1
        path = OUT / f"{cat.split(':')[1].replace(' ', '_').lower()}_{k:02d}.jpg"
        time.sleep(3)
        try:
            data = urllib.request.urlopen(urllib.request.Request(d["url"], headers=UA), timeout=60).read()
        except Exception as e:
            print("download failed", t, e)
            continue
        path.write_bytes(data)
        rows.append(f"{path.name}\t{d['title']}\t{d['license']}\t{d['artist'][:60]}\t{d['page']}")
        print("saved", path.name, len(data) // 1024, "KB", d["license"])
        if sum(1 for r in rows if r.startswith(path.name.split("_")[0])) >= 3:
            break
(OUT / "ATTRIBUTION.txt").write_text("\n".join(rows), encoding="utf-8")
