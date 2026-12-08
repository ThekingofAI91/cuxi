"""
把一份双人对谈脚本做成视频，一条命令出片。

用法：
    python make_video.py episodes/ep01.json                    # 输出到 episodes/ep01.mp4
    python make_video.py episodes/ep01.json --out out/xx.mp4
    python make_video.py episodes/ep01.json --dry-run           # 只出音频和字幕，不合成画面

依赖（装在隔离环境里，不污染项目 venv）：
    edge-tts        语音合成，免费、无需 API Key、无需信用卡
    Pillow          画立绘占位与背景曼陀罗
    imageio-ffmpeg  自带 ffmpeg 二进制，不用另外装

脚本文件格式见 episodes/example.json。
"""

from __future__ import annotations

import argparse
import array
import asyncio
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"

BG_COLOR = "0x14110B"          # 近黑的暖底，比纯黑柔和
SUB_FONT = "Microsoft YaHei"


# ---------------------------------------------------------------- 工具

def probe_duration(path: str) -> float:
    """调 ffmpeg 读媒体时长。imageio-ffmpeg 不带 ffprobe，只能从 stderr 里抠。"""
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True, errors="ignore")
    for line in r.stderr.splitlines():
        if "Duration:" in line:
            stamp = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = stamp.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    raise RuntimeError(f"读不出时长：{path}")


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    v = value.lstrip("#")
    return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))


def ass_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def wrap_text(text: str, per_line: int = 24) -> str:
    """字幕折行：先按标点断，断完还超长才硬切。别把「了。」甩到最后一行。"""
    if len(text) <= per_line:
        return text

    parts = re.split(r"(?<=[。！？，；、])", text)
    rows: list[str] = []
    current = ""
    for part in parts:
        if len(current) + len(part) <= per_line:
            current += part
        else:
            if current:
                rows.append(current)
            current = part
    if current:
        rows.append(current)

    final: list[str] = []
    for row in rows:
        while len(row) > per_line:
            final.append(row[:per_line])
            row = row[per_line:]
        if row:
            final.append(row)

    return r"\N".join(final)


def hex_to_ass(value: str) -> str:
    """#RRGGBB -> &H00BBGGRR（ASS 用 BGR 且带 alpha 前缀）"""
    r, g, b = hex_to_rgb(value)
    return f"&H00{b:02X}{g:02X}{r:02X}"


# ---------------------------------------------------------------- 语音

async def synth_line(text: str, speaker: dict, path: str) -> None:
    communicate = edge_tts.Communicate(
        text,
        speaker["voice"],
        rate=speaker.get("rate", "+0%"),
        pitch=speaker.get("pitch", "+0Hz"),
    )
    await communicate.save(path)


async def synth_with_retry(text: str, speaker: dict, path: str, tag: str, retries: int = 4) -> None:
    """
    微软那个免费接口会掐连接，实测连着发几句就 reset 一次。

    所以不并发、不图快：一次一个，句间停 0.5 秒，失败按 1.2/2.4/3.6 秒退避重试。
    宁可慢 30 秒，也别为了快把整条流水线搞成一次性的。
    """
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            await synth_line(text, speaker, path)
            if os.path.getsize(path) > 1024:
                return
            raise RuntimeError("返回的音频是空的")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            wait = 1.2 * (attempt + 1)
            print(f"      {tag} 第 {attempt + 1} 次失败（{type(exc).__name__}），{wait:.1f}s 后重试")
            await asyncio.sleep(wait)
    raise RuntimeError(f"{tag} 合成失败：{last_error}")


async def _synth_all(script: dict, workdir: Path) -> list[dict]:
    speakers = script["speakers"]
    gap = float(script.get("gap", 0.45))
    cues: list[dict] = []
    cursor = 0.0

    for idx, line in enumerate(script["lines"]):
        sp = speakers[line["s"]]
        name = f"line_{idx:03d}.mp3"
        target = str(workdir / name)
        cached = os.path.exists(target) and os.path.getsize(target) > 1024
        if not cached:
            await synth_with_retry(line["t"], sp, target, f"[{idx:02d}]")
        dur = probe_duration(target)
        cues.append({
            "idx": idx,
            "speaker": line["s"],
            "name": sp["name"],
            "text": line["t"],
            "file": name,
            "start": cursor,
            "end": cursor + dur,
        })
        cursor += dur + gap
        print(f"  [{idx:02d}] {sp['name']} {dur:5.2f}s {'复用' if cached else '新合成'}  {line['t'][:24]}")
        await asyncio.sleep(0.5)

    return cues


def synthesize(script: dict, workdir: Path) -> list[dict]:
    """整段合成共用一个事件循环，别每句都新建一个。"""
    return asyncio.run(_synth_all(script, workdir))


def build_audio(cues: list[dict], script: dict, workdir: Path) -> float:
    """句与句之间插静音，拼成一条完整音轨。"""
    gap = float(script.get("gap", 0.45))
    workdir_silence = "silence.mp3"

    subprocess.run(
        [FFMPEG, "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
         "-t", f"{gap:.2f}", "-q:a", "9", "-acodec", "libmp3lame", workdir_silence],
        cwd=workdir, check=True, capture_output=True,
    )

    entries: list[str] = []
    for cue in cues:
        entries.append(f"file '{cue['file']}'")
        entries.append(f"file '{workdir_silence}'")

    with open(workdir / "concat.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(entries) + "\n")

    subprocess.run(
        [FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", "concat.txt",
         "-c", "copy", "voice.mp3"],
        cwd=workdir, check=True, capture_output=True,
    )
    return probe_duration(str(workdir / "voice.mp3"))


# ---------------------------------------------------------------- 画面

def make_portrait(path: Path, tint: str, size: tuple[int, int] = (560, 820)) -> None:
    """没人像素材时画一个剪影占位。有了真立绘就直接替换同名文件。"""
    w, h = size
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = w // 2
    color = hex_to_rgb(tint) + (255,)
    edge = hex_to_rgb(tint)

    draw.polygon([(36, h), (140, h - 420), (420, h - 420), (524, h)], fill=color)
    draw.rectangle([cx - 42, 296, cx + 42, h - 420], fill=color)
    draw.ellipse([cx - 96, 104, cx + 96, 332], fill=color)
    draw.arc([cx - 104, 78, cx + 104, 318], start=188, end=352, fill=edge, width=3)

    img.save(path)


# ---------------------------------------------------------------- 音频

def audio_levels(mp3: Path, workdir: Path, fps: int, sr: int = 8000) -> list[float]:
    """每帧一个音量值，给中间那个环做呼吸。取 RMS 压到 0~1。"""
    wav = workdir / "_lvl.wav"
    subprocess.run(
        [FFMPEG, "-y", "-i", str(mp3), "-ac", "1", "-ar", str(sr), "-f", "wav", str(wav)],
        check=True, capture_output=True,
    )
    with wave.open(str(wav)) as fh:
        raw = fh.readframes(fh.getnframes())
    wav.unlink(missing_ok=True)

    data = array.array("h", raw)
    step = max(1, sr // fps)
    levels: list[float] = []
    for i in range(0, max(0, len(data) - step), step):
        chunk = data[i:i + step]
        power = sum(v * v for v in chunk) / len(chunk)
        levels.append(min(1.0, (power ** 0.5) / 2600.0))
    return levels


def make_bed(workdir: Path, duration: float) -> None:
    """
    配乐：三个低频正弦加一层粉噪，用 tremolo 做缓慢起伏。

    不用现成音乐库：版权是雷，而且罐头氛围音一听就是罐头。
    55 / 82.5 / 110Hz 正好是 A1 和它的五度、八度，堆出来是嗡鸣而不是旋律，
    不抢人声，只把「一间安静的房间」垫出来。
    """
    d = f"{duration:.2f}"
    fade_out_at = max(0.0, duration - 5.0)
    subprocess.run([
        FFMPEG, "-y",
        "-f", "lavfi", "-i", f"sine=frequency=55:duration={d}",
        "-f", "lavfi", "-i", f"sine=frequency=82.5:duration={d}",
        "-f", "lavfi", "-i", f"sine=frequency=110:duration={d}",
        "-f", "lavfi", "-i", f"anoisesrc=color=pink:duration={d}:amplitude=0.5",
        "-filter_complex",
        "[0]volume='0.34*(0.55+0.45*sin(2*PI*t/32))':eval=frame[a];"
        "[1]volume='0.26*(0.62+0.38*sin(2*PI*t/27+1.9))':eval=frame[b];"
        "[2]volume='0.15*(0.70+0.30*sin(2*PI*t/41+3.4))':eval=frame[c];"
        "[3]volume=0.05,lowpass=f=380,highpass=f=60[d];"
        "[a][b][c][d]amix=inputs=4:normalize=0,"
        f"afade=t=in:st=0:d=4,afade=t=out:st={fade_out_at:.2f}:d=5[out]",
        "-map", "[out]", "-ac", "1", "bed.wav",
    ], cwd=workdir, check=True, capture_output=True)


def mix_audio(workdir: Path) -> None:
    """人声原样，配乐压到 0.16。normalize=0 必须加，否则 amix 会把两边都除以二。"""
    subprocess.run([
        FFMPEG, "-y", "-i", "voice.mp3", "-i", "bed.wav",
        "-filter_complex",
        "[0:a]volume=1.0[v];[1:a]volume=0.16[b];"
        "[v][b]amix=inputs=2:duration=first:normalize=0[a]",
        "-map", "[a]", "-c:a", "aac", "-b:a", "160k", "mix.m4a",
    ], cwd=workdir, check=True, capture_output=True)


def write_ass(cues: list[dict], script: dict, path: Path, width: int, height: int) -> None:
    speakers = script["speakers"]
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    ]
    for key, sp in speakers.items():
        colour = hex_to_ass(sp.get("tint", "#E0D6C4"))
        lines.append(
            f"Style: {key},{SUB_FONT},46,{colour},{colour},&H00141009,&H90000000,"
            f"0,0,0,0,100,100,0.5,0,1,2.4,0,2,140,140,38,1"
        )

    lines += [
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for cue in cues:
        lines.append(
            f"Dialogue: 0,{ass_time(cue['start'])},{ass_time(cue['end'])},"
            f"{cue['speaker']},,0,0,0,,{wrap_text(cue['text'])}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def render_video(base, cues: list[dict], levels: list[float], duration: float,
                 workdir: Path, fps: int = 30) -> None:
    """逐帧渲染，PNG 流直接灌给 ffmpeg。不再用 overlay 拼图。"""
    import frame_design

    total = int(duration * fps)
    proc = subprocess.Popen(
        [FFMPEG, "-y",
         "-f", "image2pipe", "-framerate", str(fps), "-i", "-",
         "-i", "mix.m4a",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "160k",
         "-shortest", "-movflags", "+faststart",
         "episode.mp4"],
        cwd=workdir, stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None

    try:
        for i in range(total):
            t = i / fps
            cue = None
            for c in cues:
                if c["start"] <= t <= c["end"]:
                    cue = c
                    break

            level = levels[i] if i < len(levels) else 0.0
            frame = frame_design.draw_frame(
                base,
                phase=(t % 6.0) / 6.0,
                level=level,
                subtitle=cue["text"] if cue else "",
                speaker_name=cue["name"] if cue else "",
                accent=cue["accent"] if cue else (224, 200, 160),
            )
            buf = io.BytesIO()
            frame.convert("RGB").save(buf, format="PNG")
            proc.stdin.write(buf.getvalue())

            if i % 300 == 0:
                print(f"      渲染 {i}/{total} 帧")
    finally:
        proc.stdin.close()
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError("视频编码失败")


# ---------------------------------------------------------------- 主流程

def main() -> int:
    parser = argparse.ArgumentParser(description="把对谈脚本做成视频")
    parser.add_argument("script", help="脚本 JSON 路径")
    parser.add_argument("--out", default=None, help="输出 mp4 路径")
    parser.add_argument("--dry-run", action="store_true", help="只出音频与字幕")
    parser.add_argument("--keep", action="store_true", help="保留中间文件")
    args = parser.parse_args()

    script_path = Path(args.script).resolve()
    script = json.loads(script_path.read_text(encoding="utf-8"))

    out_path = Path(args.out).resolve() if args.out else script_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    workdir = out_path.parent / f"_{out_path.stem}_build"
    workdir.mkdir(parents=True, exist_ok=True)

    keys = list(script["speakers"].keys())
    if len(keys) != 2:
        print("脚本里必须正好两个说话人", file=sys.stderr)
        return 1

    print(f"[1/5] 合成语音：{len(script['lines'])} 句")
    cues = synthesize(script, workdir)

    print("[2/5] 拼接音轨 + 配乐")
    duration = build_audio(cues, script, workdir)
    make_bed(workdir, duration)
    mix_audio(workdir)
    print(f"      总时长 {duration:.1f}s")

    print("[3/5] 准备立绘")
    left_key, right_key = keys
    paths: dict[str, str] = {}
    for key, filename in ((left_key, "left.png"), (right_key, "right.png")):
        sp = script["speakers"][key]
        target = workdir / filename
        portrait = sp.get("portrait")
        if portrait:
            src = (script_path.parent / portrait).resolve()
            if src.exists():
                shutil.copy2(src, target)
                paths["left" if key == left_key else "right"] = str(target)
                print(f"      {sp['name']}：用自带立绘 {src.name}")
                continue
        make_portrait(target, sp.get("tint", "#D8CBB0"))
        paths["left" if key == left_key else "right"] = str(target)
        print(f"      {sp['name']}：占位剪影（把立绘放到 {portrait or '同名路径'} 即可替换）")

    for cue in cues:
        cue["accent"] = hex_to_rgb(script["speakers"][cue["speaker"]].get("tint", "#E0D6C4"))

    if args.dry_run:
        make_bed(workdir, duration)
        mix_audio(workdir)
        shutil.copy2(workdir / "mix.m4a", out_path.with_suffix(".m4a"))
        print(f"dry-run 完成：{out_path.with_suffix('.m4a')}")
        return 0

    print("[4/5] 渲染画面")
    import frame_design

    base = frame_design.build_base(paths, script.get("episode", "EP. 01"))
    levels = audio_levels(workdir / "mix.m4a", workdir, fps=30)

    print("[5/5] 编码")
    render_video(base, cues, levels, duration, workdir, fps=30)
    shutil.copy2(workdir / "episode.mp4", out_path)

    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)

    print(f"完成：{out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
