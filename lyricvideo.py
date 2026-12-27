"""Song in, cinematic lyric video out. Runs inside GitHub Actions."""
import difflib, json, os, re, subprocess, sys, tempfile
from pathlib import Path
import requests

FPS, FADE = 30, 18                      # 18 frames = 0.6 s cross-dissolve
MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
SIZES = {"wide": (1920, 1080), "vertical": (1080, 1920)}
ROOT = Path(__file__).resolve().parent
FALLBACK = ["sunrise over mountains", "ocean waves slow motion", "light through forest",
            "clouds timelapse golden", "stars night sky", "river in valley",
            "field in the wind", "rain on window"]
ATTACH = re.compile(r"https://github\.com/user-attachments/(?:files|assets)/[^\s)\"'>\]]+")

def run(*args):
    subprocess.run([str(a) for a in args], check=True)

def ffmpeg(*args):
    run("ffmpeg", "-y", "-v", "error", *args)

def duration(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                   "-of", "csv=p=0", str(path)])
    return float(out)

def is_picture(path):
    codec = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)]).decode().strip()
    return codec in ("png", "mjpeg", "webp")

def download(url, path):
    headers = {}
    if url.startswith("https://github.com/") and os.getenv("GH_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
    with requests.get(url, headers=headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return path

# ---------- AI ----------
def ask_ai(system, user):
    acct, token = os.getenv("CF_ACCOUNT_ID"), os.getenv("CF_API_TOKEN")
    if not (acct and token):
        return None
    try:
        r = requests.post(f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{MODEL}",
            headers={"Authorization": "Bearer " + token}, timeout=180,
            json={"messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}],
                  "max_tokens": 4000, "temperature": 0.4})
        r.raise_for_status()
        res = r.json()["result"]
        out = res.get("response") or res["choices"][0]["message"]["content"]
        if isinstance(out, str):
            out = json.loads(out[out.index("{"): out.rindex("}") + 1])
        return out
    except Exception as e:
        print("AI step failed:", e)
        return None

# ---------- lyrics ----------
def transcribe(audio, hint=""):
    from faster_whisper import WhisperModel
    model = WhisperModel("medium", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(audio), word_timestamps=True,
                                   condition_on_previous_text=False,
                                   initial_prompt=hint[:600] or None)
    words, lines = [], []
    for s in segments:
        lines.append({"start": s.start, "end": s.end, "text": s.text.strip()})
        words += [(w.word, w.start, w.end) for w in (s.words or [])]
    return words, lines

norm = lambda w: re.sub(r"[^a-z0-9]", "", w.lower())

def clean_lyrics(text):
    """Drop blank lines and headings such as [Chorus] or 'Verse 2:'."""
    head = re.compile(r"^(\[.*\]|\(?(verse|chorus|bridge|intro|outro|pre-?chorus|tag)\s*\d*\)?:?)$", re.I)
    return [l.strip() for l in text.splitlines() if l.strip() and not head.match(l.strip())]

def align(lyrics, heard, total):
    """Put timestamps on the user's lyric lines using the words Whisper heard."""
    mine = [(norm(w), i) for i, line in enumerate(lyrics) for w in line.split() if norm(w)]
    theirs = [(norm(w), s, e) for w, s, e in heard if norm(w)]
    sm = difflib.SequenceMatcher(None, [m[0] for m in mine], [t[0] for t in theirs], autojunk=False)
    found = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            line = mine[a + k][1]
            s, e = theirs[b + k][1:]
            lo, hi = found.get(line, (s, e))
            found[line] = (min(lo, s), max(hi, e))
    out, i = [], 0
    while i < len(lyrics):
        if i in found:
            out.append({"start": found[i][0], "end": found[i][1], "text": lyrics[i]})
            i += 1
            continue
        j = i                                    # share the gap between unmatched lines
        while j < len(lyrics) and j not in found:
            j += 1
        a = out[-1]["end"] if out else max(0, found.get(j, (total * .05,))[0] - 3 * (j - i))
        b = found[j][0] if j in found else min(total, a + 3 * (j - i))
        step = max(b - a, .5 * (j - i)) / (j - i)
        for k in range(i, j):
            out.append({"start": a + step * (k - i), "end": a + step * (k - i + 1), "text": lyrics[k]})
        i = j
    matched = len(found) / max(1, len(lyrics))
    return out, matched

# ---------- scenes ----------
def make_scenes(lines, total, target=7.0):
    """Cut the song into shots that change on lyric lines; fill long instrumentals."""
    cuts = [0.0]
    for t in [l["start"] for l in lines] + [total]:
        while t - cuts[-1] > target * 1.7:
            cuts.append(cuts[-1] + target)
        if t - cuts[-1] >= target * .7 and total - t >= 3:
            cuts.append(t)
    cuts.append(total)
    scenes = []
    for a, b in zip(cuts, cuts[1:]):
        words = " / ".join(l["text"] for l in lines if a <= l["start"] < b)
        scenes.append({"start": a, "end": b, "lyric": words, "query": "", "clip": None})
    return scenes

def plan_queries(scenes, lines, style):
    listing = "\n".join(f'{i+1}. {s["lyric"] or "(instrumental)"}' for i, s in enumerate(scenes))
    ans = ask_ai(
        "You are a music video director choosing stock footage. Read the whole song first, then give "
        "each numbered scene a short stock-video search (3 to 6 words) showing something filmable that "
        "fits its meaning and mood. Translate metaphors into images. Keep one consistent visual style. "
        'Reply with JSON only: {"queries": ["...", ...]} with one entry per scene.',
        f"Style wishes: {style or 'cinematic'}\nLyrics:\n" + "\n".join(l["text"] for l in lines)
        + f"\n\nScenes ({len(scenes)}):\n{listing}")
    q = (ans or {}).get("queries") or []
    for i, s in enumerate(scenes):
        s["query"] = str(q[i]) if i < len(q) else f'{FALLBACK[i % len(FALLBACK)]} {style}'.strip()

def find_clip(query, need, shape, used):
    r = requests.get("https://api.pexels.com/v1/videos/search", timeout=60,
        headers={"Authorization": os.environ["PEXELS_API_KEY"]},
        params={"query": query, "per_page": 15,
                "orientation": "portrait" if shape == "vertical" else "landscape"})
    r.raise_for_status()
    videos = [v for v in r.json().get("videos", []) if v["id"] not in used]
    videos.sort(key=lambda v: v["duration"] < need)          # long enough first, else keep ranking
    want = max(SIZES[shape])
    for v in videos:
        files = [f for f in v["video_files"] if f.get("file_type") == "video/mp4" and f.get("width")]
        if files:
            best = min(files, key=lambda f: abs(max(f["width"], f["height"]) - want))
            return {"id": v["id"], "url": best["link"], "page": v["url"],
                    "by": v["user"]["name"], "thumb": v["image"]}
    return None

def fill_clips_avoiding(p, rejected):
    used = set(rejected) | {s["clip"]["id"] for s in p["scenes"] if s["clip"] and "id" in s["clip"]}
    for s in p["scenes"]:
        if s["clip"]:
            continue
        need = s["end"] - s["start"] + FADE / FPS
        for q in (s["query"], " ".join(s["query"].split()[:2]), FALLBACK[0], FALLBACK[1]):
            s["clip"] = find_clip(q, need, p["shape"], used)
            if s["clip"]:
                used.add(s["clip"]["id"])
                break
        if not s["clip"]:
            raise RuntimeError(f"No footage found for '{s['query']}'")

# ---------- render ----------
def ass_time(t):
    cs = int(round(t * 100))
    return f"{cs//360000}:{cs//6000%60:02}:{cs//100%60:02}.{cs%100:02}"

def write_subs(p, path):
    w, h = SIZES[p["shape"]]
    st = p["text"]
    rgb = st["colour"].lstrip("#")
    colour = "&H00" + rgb[4:6] + rgb[2:4] + rgb[0:2]
    align_code = {"bottom": 2, "middle": 5, "top": 8}[st["position"]]
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: L,{st["font"]},{st["size"]},{colour},{colour},&H64000000,&H80000000,0,0,0,0,100,100,1,0,1,2,3,{align_code},100,100,{h//9},1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    rows, lines = [], p["lines"]
    for i, l in enumerate(lines):
        start = max(0, l["start"] + p["offset"] - .15)
        nxt = lines[i + 1]["start"] + p["offset"] - .15 if i + 1 < len(lines) else 1e9
        end = min(nxt, l["end"] + p["offset"] + .6)
        text = re.sub(r"[{}\\]", "", l["text"])
        if end > start:
            rows.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},L,,0,0,0,,{{\\fad(250,200)}}{text}")
    path.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")

ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-an"]

def render(p, audio, work, out):
    w, h = SIZES[p["shape"]]
    total = duration(audio)
    marks = [round(s["start"] * FPS) for s in p["scenes"]] + [round(total * FPS)]
    counts = [b - a for a, b in zip(marks, marks[1:])]
    segs, parts = [], []
    for i, (s, n) in enumerate(zip(p["scenes"], counts)):
        src = work / f"src{i}"
        download(s["clip"]["url"], src)
        seg = work / f"seg{i}.mp4"
        still = is_picture(src)
        loop = ["-loop", "1"] if still else ["-stream_loop", "-1"]
        push = (f",zoompan=z='min(1+0.0006*on,1.2)':d=1:x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':s={w}x{h}:fps={FPS}"
                if still else "")
        vf = (f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={FPS}{push},"
              "eq=contrast=1.06:saturation=1.08:brightness=-0.04,vignette=PI/5,setsar=1,format=yuv420p")
        ffmpeg(*loop, "-i", src, "-vf", vf, "-frames:v", n + FADE, *ENC, seg)
        src.unlink()
        segs.append(seg)
    for i, (seg, n) in enumerate(zip(segs, counts)):
        part = work / f"part{i}.mp4"
        if i == 0:
            ffmpeg("-i", seg, "-vf", f"trim=end_frame={n}", *ENC, part)
        else:
            prev = counts[i - 1]
            fade = min(FADE, n - 1)
            graph = (f"[0:v]trim=start_frame={prev}:end_frame={prev+fade},setpts=PTS-STARTPTS[a];"
                     f"[1:v]split[x][y];[x]trim=end_frame={fade},setpts=PTS-STARTPTS[b];"
                     f"[y]trim=start_frame={fade}:end_frame={n},setpts=PTS-STARTPTS[c];"
                     f"[a][b]xfade=transition=fade:duration={fade/FPS}:offset=0,fps={FPS}[d];"
                     f"[d][c]concat=n=2:v=1[v]")
            ffmpeg("-i", segs[i - 1], "-i", seg, "-filter_complex", graph, "-map", "[v]", *ENC, part)
        parts.append(part)
    (work / "list.txt").write_text("".join(f"file '{x.name}'\n" for x in parts))
    joined = work / "joined.mp4"
    ffmpeg("-f", "concat", "-safe", "0", "-i", work / "list.txt", "-c", "copy", joined)
    subs = work / "lyrics.ass"
    write_subs(p, subs)
    vf = (f"ass={subs}:fontsdir={ROOT/'fonts'},fade=t=in:d=1,"
          f"fade=t=out:st={max(0, total-2):.2f}:d=2")
    ffmpeg("-i", joined, "-i", audio, "-vf", vf, "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "256k", "-t", f"{total:.3f}", "-movflags", "+faststart", out)

# ---------- edits ----------
def apply_edits(p, comment):
    urls = ATTACH.findall(comment)
    prompt = ATTACH.sub("", re.sub(r"!?\[[^\]]*\]\(([^)]*)\)", r"\1", comment)).strip()
    if urls:                                             # "scene 4" + an attached clip or photo
        nums = [int(n) for n in re.findall(r"(?:scene|shot)\s*#?\s*(\d+)", prompt, re.I)]
        if len(nums) != len(urls):
            raise ValueError("Say which scene each upload is for, e.g. 'scene 4' plus one file.")
        for n, url in zip(nums, urls):
            check_scene(p, n)
            p["scenes"][n - 1]["clip"] = {"url": url, "upload": True}
        return
    state = {"text": p["text"], "offset": p["offset"], "shape": p["shape"],
             "scenes": [[i + 1, s["lyric"], s["query"]] for i, s in enumerate(p["scenes"])],
             "lines": [[i + 1, l["text"]] for i, l in enumerate(p["lines"])]}
    ans = ask_ai(
        "Turn a video edit request into JSON: {\"ops\": [...]}. Allowed ops:\n"
        '{"op":"clip","scene":n,"query":"3-6 word stock search"}\n'
        '{"op":"lyric","line":n,"text":"new words"}\n'
        '{"op":"timing","seconds":x}  (positive = words appear later)\n'
        '{"op":"style","size":n,"colour":"#RRGGBB","position":"top|middle|bottom","font":"name"}\n'
        '{"op":"shape","value":"wide|vertical"}\n'
        "Include only what was asked. JSON only.",
        f"Current video: {json.dumps(state)}\nRequest: {prompt}")
    ops = (ans or {}).get("ops")
    if not ops:                                          # works even without the AI
        m = re.match(r"\s*(?:scene|shot)\s*#?\s*(\d+)\s*[:\-]\s*(.+)", prompt, re.I)
        if not m:
            raise ValueError("I didn't understand. Try: 'scene 3: calm lake at dawn'.")
        ops = [{"op": "clip", "scene": int(m[1]), "query": m[2]}]
    for o in ops:
        if o["op"] == "clip":
            check_scene(p, int(o["scene"]))
            s = p["scenes"][int(o["scene"]) - 1]
            old = s["clip"]
            s["query"], s["clip"] = str(o["query"]), None
            if old and "id" in old:
                p.setdefault("rejected", []).append(old["id"])
        elif o["op"] == "lyric":
            n = int(o["line"])
            if not 1 <= n <= len(p["lines"]):
                raise ValueError(f"There is no lyric line {n}.")
            p["lines"][n - 1]["text"] = str(o["text"])
        elif o["op"] == "timing":
            p["offset"] += float(o["seconds"])
        elif o["op"] == "style":
            st = p["text"]
            if o.get("size"):
                st["size"] = max(24, min(160, int(o["size"])))
            if re.fullmatch(r"#[0-9a-fA-F]{6}", str(o.get("colour", ""))):
                st["colour"] = o["colour"]
            if o.get("position") in ("top", "middle", "bottom"):
                st["position"] = o["position"]
            if o.get("font"):
                st["font"] = re.sub(r"[^\w \-]", "", str(o["font"]))
        elif o["op"] == "shape" and o.get("value") in SIZES and o["value"] != p["shape"]:
            p["shape"] = o["value"]
            for s in p["scenes"]:
                if not s["clip"].get("upload"):
                    s["clip"] = None
    for s in p["scenes"]:                                # keep storyboard words current
        s["lyric"] = " / ".join(l["text"] for l in p["lines"] if s["start"] <= l["start"] < s["end"])

def check_scene(p, n):
    if not 1 <= n <= len(p["scenes"]):
        raise ValueError(f"There is no scene {n}. This video has {len(p['scenes'])}.")

# ---------- GitHub ----------
def field(body, label):
    m = re.search(rf"### {re.escape(label)}[^\n]*\n(.*?)(?=\n### |\Z)", body or "", re.S)
    v = m[1].strip() if m else ""
    return "" if v == "_No response_" else v

def get_audio(source, work):
    url = ATTACH.search(source)
    if url:
        return download(url[0], work / "audio")
    local = (ROOT / "songs" / source.strip()).resolve()
    if local.parent != ROOT / "songs" or not local.is_file():
        raise ValueError("Attach an MP3, or type the exact name of a file in the songs folder.")
    return local

def say(repo, issue, text):
    run("gh", "issue", "comment", issue, "--repo", repo, "--body", text[:65000])

def publish(repo, issue, video):
    tag = f"song-{issue}"
    if subprocess.run(["gh", "release", "view", tag, "--repo", repo], capture_output=True).returncode:
        run("gh", "release", "create", tag, "--repo", repo, "--title", f"Lyric video #{issue}",
            "--notes", "Latest render")
    run("gh", "release", "upload", tag, video, "--clobber", "--repo", repo)
    return f"https://github.com/{repo}/releases/download/{tag}/{video.name}"

def storyboard(p, url, warning):
    rows = []
    for i, s in enumerate(p["scenes"]):
        c = s["clip"]
        pic = f'<img src="{c["thumb"]}" width="160">' if c.get("thumb") else "your upload"
        words = (s["lyric"] or "(instrumental)").replace("|", "/")
        rows.append(f'| {i+1} | {int(s["start"]//60)}:{int(s["start"]%60):02} | {pic} | {words} |')
    credits = ", ".join(sorted({s["clip"]["by"] for s in p["scenes"] if s["clip"].get("by")}))
    return (f"### [Download your video]({url})\n{warning}\n"
            "Fix it with one comment, for example:\n- `scene 3: calm lake at sunrise`\n"
            "- `make the words bigger and gold, and show them 1 second later`\n"
            "- `scene 5` with your own clip or photo attached\n\n"
            "| Scene | Time | Footage | Words |\n|--|--|--|--|\n" + "\n".join(rows) +
            f"\n\n**Credits for your video description:** Footage from Pexels (https://www.pexels.com): {credits}")

def commit(path, issue):
    run("git", "config", "user.name", "lyric-video-bot")
    run("git", "config", "user.email", "actions@users.noreply.github.com")
    run("git", "add", path)
    if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode:
        run("git", "commit", "-m", f"Save video project #{issue}")
        run("git", "pull", "--rebase")
        run("git", "push")

def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repo = os.environ["GITHUB_REPOSITORY"]
    issue = str(event["issue"]["number"])
    body = event["issue"]["body"]
    saved = ROOT / "projects" / f"issue-{issue}.json"
    try:
        if not os.getenv("PEXELS_API_KEY"):
            raise ValueError("Add the PEXELS_API_KEY secret (see README), then reopen this issue.")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            audio = get_audio(field(body, "Song"), work)
            warning = ""
            if "comment" in event:
                if not saved.exists():
                    raise ValueError("No saved video yet. Close and reopen the issue to build it.")
                p = json.loads(saved.read_text())
                apply_edits(p, event["comment"]["body"])
            else:
                say(repo, issue, "Got it. Listening to your song and building the video now.")
                total = duration(audio)
                pasted = clean_lyrics(field(body, "Lyrics"))
                words, lines = transcribe(audio, " ".join(pasted))
                if pasted:
                    lines, matched = align(pasted, words, total)
                    if matched < .7:
                        warning = "\n**Check the timing:** I could not clearly hear some lines.\n"
                else:
                    warning = "\n**Check the words:** these were guessed from the audio.\n"
                if not os.getenv("CF_API_TOKEN"):
                    warning += "\n**No AI key yet:** footage is generic scenery, not matched to lyrics.\n"
                style = field(body, "Look and feel")
                shape = "vertical" if "Vertical" in field(body, "Shape") else "wide"
                p = {"shape": shape, "offset": 0.0, "lines": lines,
                     "text": {"font": "DejaVu Serif", "size": 68, "colour": "#FFF4D6", "position": "bottom"},
                     "scenes": make_scenes(lines, total)}
                plan_queries(p["scenes"], lines, style)
            fill_clips_avoiding(p, set(p.get("rejected", [])))
            video = work / f"lyric-video-{issue}.mp4"
            render(p, audio, work, video)
            url = publish(repo, issue, video)
            saved.parent.mkdir(exist_ok=True)
            saved.write_text(json.dumps(p, indent=1))
            commit(saved, issue)
            say(repo, issue, storyboard(p, url, warning))
    except Exception as e:
        msg = str(e) if isinstance(e, ValueError) else "Something broke. Open the Actions tab for the log."
        say(repo, issue, "Could not finish: " + msg)
        raise

if __name__ == "__main__":
    main()
