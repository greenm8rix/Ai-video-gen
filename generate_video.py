#!/usr/bin/env python3
"""
Kids Music Video Generator
1. Kill ComfyUI (free VRAM) → Start ACE-Step with 1.7B LM
2. ACE-Step generates song + lyrics (LM writes/follows lyrics)
3. Kill ACE-Step → Start ComfyUI
4. Flux generates character images per lyric segment (batch)
5. Kill ComfyUI → FFmpeg pieces images + audio into final video
"""

import requests
import json
import time
import subprocess
import os
import re
import sys
import urllib.parse

# Config
ACESTEP_URL = "http://127.0.0.1:8001"
COMFYUI_URL = "http://127.0.0.1:8188"
OUTPUT_DIR = "/opt/pipeline/output"
COMFYUI_OUTPUT = "/opt/ComfyUI/output"
ACESTEP_DIR = "/opt/ACE-Step-1.5"

# Character style prefix for all image prompts
CHAR_STYLE = "Pixar 3D animated character, cute kids cartoon style, colorful, bright lighting, happy mood, "


def kill_all_gpu():
    """Kill all GPU-using processes to free VRAM."""
    subprocess.run("kill $(pgrep -f 'ComfyUI/main.py') 2>/dev/null", shell=True)
    subprocess.run("kill $(pgrep -f 'acestep-api') 2>/dev/null", shell=True)
    subprocess.run("kill $(pgrep -f 'acestep') 2>/dev/null", shell=True)
    time.sleep(3)
    vram = get_vram()
    print(f"  VRAM cleared: {vram}")


def get_vram():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True
    )
    return r.stdout.strip()


def start_acestep():
    """Start ACE-Step API with 1.7B LM. Must have free VRAM (~14.5GB needed)."""
    print("  Starting ACE-Step with 1.7B LM...")
    env = os.environ.copy()
    env["PATH"] = "/root/.local/bin:" + env.get("PATH", "")
    subprocess.Popen(
        ["bash", "-c",
         "cd /opt/ACE-Step-1.5 && ACESTEP_DEVICE=cuda ACESTEP_LM_BACKEND=pt "
         "ACESTEP_LM_MODEL_PATH=acestep-5Hz-lm-1.7B uv run acestep-api"],
        stdout=open("/tmp/acestep.log", "w"),
        stderr=subprocess.STDOUT,
        env=env
    )

    # Wait for API to be ready
    for i in range(60):
        time.sleep(3)
        try:
            r = requests.get(f"{ACESTEP_URL}/docs", timeout=2)
            if r.status_code == 200:
                print(f"  ACE-Step ready! VRAM: {get_vram()}")

                # Verify LM loaded by checking logs
                with open("/tmp/acestep.log") as f:
                    log = f.read()
                if "5Hz LM initialized successfully" in log:
                    print("  1.7B LM loaded successfully")
                    return True
                elif "LLM model failed to load" in log:
                    print("  WARNING: LM failed to load! Songs won't follow prompts.")
                    return False
        except:
            pass
        if i % 5 == 0 and i > 0:
            print(f"  Still loading... ({i*3}s)")

    print("  ERROR: ACE-Step failed to start")
    return False


def start_comfyui():
    """Start ComfyUI. Must have ACE-Step killed first."""
    print("  Starting ComfyUI...")
    subprocess.Popen(
        ["python3", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--dont-print-server"],
        cwd="/opt/ComfyUI",
        stdout=open("/tmp/comfyui.log", "w"),
        stderr=subprocess.STDOUT
    )

    for i in range(60):
        time.sleep(2)
        try:
            r = requests.get(f"{COMFYUI_URL}/system_stats", timeout=2)
            if r.status_code == 200:
                print(f"  ComfyUI ready! VRAM: {get_vram()}")
                return True
        except:
            pass
        if i % 5 == 0 and i > 0:
            print(f"  Still loading... ({i*2}s)")

    print("  ERROR: ComfyUI failed to start")
    return False


def generate_song(prompt, lyrics="", duration=60):
    """Submit song generation to ACE-Step (flat JSON, thinking=true)."""
    print(f"[SONG] Generating: {prompt[:80]}...")

    # Flat JSON - NOT nested in params!
    payload = {
        "prompt": prompt,
        "lyrics": lyrics,
        "audio_duration": duration,
        "thinking": True,
        "bpm": 140,
        "vocal_language": "en",
    }

    resp = requests.post(f"{ACESTEP_URL}/release_task", json=payload)
    data = resp.json()
    task_id = data["data"]["task_id"]
    print(f"  Task queued: {task_id}")

    # Poll for completion
    while True:
        time.sleep(5)
        resp = requests.post(f"{ACESTEP_URL}/query_result", json={
            "task_id_list": [task_id]
        })
        result = resp.json()
        task_data = result["data"][0]
        status = task_data["status"]

        if status == 1:  # completed
            results = json.loads(task_data["result"])
            r = results[0]
            audio_url = r["file"]
            metas = r.get("metas", {})
            gen_info = r.get("generation_info", "")

            # Get the actual audio file path
            if "path=" in audio_url:
                audio_file = urllib.parse.unquote(audio_url.split("path=")[-1])
            else:
                audio_file = audio_url

            actual_lyrics = metas.get("lyrics", "")
            actual_prompt = metas.get("prompt", "")

            # Parse refined caption from generation_info
            refined_caption = ""
            if "Refined Caption:" in gen_info:
                start = gen_info.index("Refined Caption:") + len("Refined Caption:")
                # Find next line starting with -
                rest = gen_info[start:]
                end = rest.find("\n-")
                refined_caption = rest[:end].strip() if end > 0 else rest[:500].strip()

            print(f"  Song done! BPM: {metas.get('bpm')}, Duration: {metas.get('duration')}s")
            print(f"  Audio: {audio_file}")
            if actual_lyrics:
                print(f"  Lyrics (first 200): {actual_lyrics[:200]}")
            if refined_caption:
                print(f"  Caption: {refined_caption[:200]}")

            return {
                "audio_file": audio_file,
                "lyrics": actual_lyrics,
                "caption": refined_caption,
                "prompt": actual_prompt,
                "metas": metas,
                "duration": metas.get("duration", duration)
            }

        elif status == 2:  # failed
            print("  FAILED! Check /tmp/acestep.log")
            return None
        else:
            print("  Generating...", end="\r")


def lyrics_to_scenes(lyrics, caption, duration_sec):
    """Parse lyrics into scene descriptions for Flux image generation."""
    scenes = []

    # Use actual lyrics if available — each verse/chorus becomes a scene
    if lyrics and len(lyrics.strip()) > 20:
        # Split by section headers like [Verse 1], [Chorus], etc.
        sections = re.split(r'\[(?:Verse|Chorus|Bridge|Outro|Intro)[^\]]*\]', lyrics)
        sections = [s.strip() for s in sections if s.strip() and len(s.strip()) > 10]

        if sections:
            scenes = sections
        else:
            # No section headers, split by double newlines or every 4 lines
            lines = [l.strip() for l in lyrics.strip().split("\n") if l.strip()]
            chunk_size = max(2, len(lines) // 6)
            for i in range(0, len(lines), chunk_size):
                chunk = " ".join(lines[i:i + chunk_size])
                if len(chunk) > 10:
                    scenes.append(chunk)

    # Fall back to refined caption
    elif caption:
        sentences = re.split(r'[.!?]+', caption)
        scenes = [s.strip() for s in sentences if len(s.strip()) > 20]

    # Last resort
    if not scenes:
        scenes = [
            "A cute bear dancing happily in a colorful forest",
            "Animal friends playing music together",
            "A magical party with confetti and balloons",
            "Characters jumping and clapping their hands",
            "A rainbow over a happy forest celebration",
            "All the animal friends waving goodbye",
        ]

    # Cap at reasonable number (1 image per ~8 seconds of audio)
    max_scenes = max(4, int(duration_sec / 8))
    scenes = scenes[:max_scenes]

    print(f"  {len(scenes)} scenes from lyrics:")
    for i, s in enumerate(scenes):
        print(f"    {i+1}. {s[:70]}...")

    return scenes


def generate_images(scenes):
    """Batch generate Flux images via ComfyUI API — one per scene."""
    print(f"[IMAGES] Generating {len(scenes)} images...")

    image_files = []

    for i, scene_text in enumerate(scenes):
        prompt_text = CHAR_STYLE + scene_text

        workflow = {
            "prompt": {
                "1": {
                    "class_type": "UnetLoaderGGUF",
                    "inputs": {"unet_name": "flux-2-klein-4b-Q5_K_M.gguf"}
                },
                "2": {
                    "class_type": "CLIPLoader",
                    "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2"}
                },
                "3": {
                    "class_type": "VAELoader",
                    "inputs": {"vae_name": "flux2-vae.safetensors"}
                },
                "4": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"clip": ["2", 0], "text": prompt_text}
                },
                "5": {
                    "class_type": "EmptyLatentImage",
                    "inputs": {"width": 1024, "height": 1024, "batch_size": 1}
                },
                "6": {
                    "class_type": "KSampler",
                    "inputs": {
                        "model": ["1", 0],
                        "positive": ["4", 0],
                        "negative": ["4", 0],
                        "latent_image": ["5", 0],
                        "seed": 42 + i,
                        "control_after_generate": "fixed",
                        "steps": 4,
                        "cfg": 1.0,
                        "sampler_name": "euler",
                        "scheduler": "simple",
                        "denoise": 1.0
                    }
                },
                "7": {
                    "class_type": "VAEDecode",
                    "inputs": {"samples": ["6", 0], "vae": ["3", 0]}
                },
                "8": {
                    "class_type": "SaveImage",
                    "inputs": {"images": ["7", 0], "filename_prefix": f"scene_{i:03d}"}
                }
            }
        }

        resp = requests.post(f"{COMFYUI_URL}/prompt", json=workflow)
        result = resp.json()

        if "error" in result and result["error"]:
            print(f"  Scene {i+1} ERROR: {result['error']}")
            continue

        prompt_id = result["prompt_id"]
        print(f"  Scene {i+1}/{len(scenes)} queued...", end=" ")

        # Poll for completion
        while True:
            time.sleep(2)
            try:
                hist = requests.get(f"{COMFYUI_URL}/history/{prompt_id}").json()
                if prompt_id in hist:
                    entry = hist[prompt_id]
                    status_str = entry.get("status", {}).get("status_str", "")
                    if status_str == "success":
                        imgs = entry.get("outputs", {}).get("8", {}).get("images", [])
                        if imgs:
                            filepath = os.path.join(COMFYUI_OUTPUT, imgs[0]["filename"])
                            image_files.append(filepath)
                            print(f"done ({imgs[0]['filename']})")
                        break
                    elif "error" in status_str.lower():
                        print("FAILED")
                        break
            except:
                pass

    print(f"  {len(image_files)} images generated")
    return image_files


def create_video(audio_file, image_files, output_name="kids_music_video"):
    """FFmpeg: slideshow of images synced to audio."""
    print(f"[VIDEO] {len(image_files)} images + audio → video...")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Get audio duration
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", audio_file],
        capture_output=True, text=True
    )
    audio_duration = float(probe.stdout.strip()) if probe.stdout.strip() else 60.0
    secs_per_image = audio_duration / len(image_files)

    # Create concat file
    concat_file = os.path.join(OUTPUT_DIR, "concat.txt")
    with open(concat_file, "w") as f:
        for img in image_files:
            f.write(f"file '{img}'\n")
            f.write(f"duration {secs_per_image}\n")
        f.write(f"file '{image_files[-1]}'\n")

    output_path = os.path.join(OUTPUT_DIR, f"{output_name}.mp4")

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", concat_file,
        "-i", audio_file,
        "-vf", "scale=1024:1024,format=yuv420p",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        output_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode == 0:
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  Video: {output_path} ({size_mb:.1f} MB)")
        return output_path
    else:
        print(f"  FFmpeg error: {result.stderr[-500:]}")
        return None


def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else \
        "A fun upbeat kids pop song about a dancing bear and his animal friends having a party in the forest, cheerful children vocals, catchy fun melody"

    lyrics = sys.argv[2] if len(sys.argv) > 2 else ""

    duration = int(sys.argv[3]) if len(sys.argv) > 3 else 60

    print("=" * 60)
    print("KIDS MUSIC VIDEO GENERATOR")
    print("=" * 60)

    # STEP 1: Kill everything, start ACE-Step with full VRAM for 1.7B LM
    print("\n[SETUP] Clearing VRAM for ACE-Step...")
    kill_all_gpu()
    if not start_acestep():
        print("FATAL: ACE-Step could not start with LM")
        return

    # STEP 2: Generate song
    song = generate_song(prompt, lyrics, duration)
    if not song:
        print("FATAL: Song generation failed")
        return

    # STEP 3: Kill ACE-Step, start ComfyUI for image generation
    print("\n[SWAP] Killing ACE-Step → Starting ComfyUI...")
    subprocess.run("kill $(pgrep -f acestep) 2>/dev/null", shell=True)
    time.sleep(3)
    print(f"  VRAM after ACE-Step kill: {get_vram()}")

    if not start_comfyui():
        print("FATAL: ComfyUI could not start")
        return

    # STEP 4: Generate images from lyrics
    scenes = lyrics_to_scenes(song["lyrics"], song["caption"], song["duration"])
    image_files = generate_images(scenes)

    if not image_files:
        print("FATAL: No images generated")
        return

    # STEP 5: Kill ComfyUI, create video
    print("\n[FINALIZE] Killing ComfyUI, creating video...")
    subprocess.run("kill $(pgrep -f 'ComfyUI/main.py') 2>/dev/null", shell=True)
    time.sleep(2)

    video = create_video(song["audio_file"], image_files)

    if video:
        print("\n" + "=" * 60)
        print(f"SUCCESS!")
        print(f"  Video:  {video}")
        print(f"  Audio:  {song['audio_file']}")
        print(f"  Images: {len(image_files)} scenes")
        print(f"  VRAM:   {get_vram()}")
        print("=" * 60)


if __name__ == "__main__":
    main()
