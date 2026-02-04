#!/usr/bin/env python3
"""
YouTube Live Comments → Kids Music Videos Orchestrator
Runs on VAST RTX 3090. Coordinates ACE-Step, ComfyUI Flux, and MuseTalk.
"""

import asyncio
import json
import uuid
import time
import os
import subprocess
import random
import urllib.request
import urllib.parse
import websocket
import io
import struct

# ─── CONFIG ───────────────────────────────────────────────────────────
ACESTEP_URL = "http://localhost:8001"
COMFYUI_URL = "http://localhost:8188"
MUSETALK_DIR = "/opt/MuseTalk"
OUTPUT_DIR = "/opt/pipeline/output"
CHARACTERS_DIR = "/opt/pipeline/characters"
QUEUE_MAX = 5

# Safety blocklist
BLOCKED_WORDS = [
    "kill", "die", "death", "blood", "gun", "shoot", "hate", "stupid",
    "ugly", "fat", "sex", "nude", "naked", "porn", "drug", "alcohol",
    "beer", "wine", "cigarette", "smoke", "violence", "fight", "war",
    "bomb", "terror", "racist", "slur", "damn", "hell", "ass", "shit",
    "fuck", "bitch", "crap", "dick", "pussy", "cock", "whore", "slut",
    "nigger", "faggot", "retard", "suicide", "cutting", "abuse",
]

# Character styles for Flux prompts
CHARACTER_STYLES = [
    "a cute cartoon bear wearing a colorful bowtie, kid-friendly, bright colors, simple background, 3D render style",
    "an adorable cartoon cat with big eyes wearing a party hat, kid-friendly, pastel colors, simple background, 3D render style",
    "a friendly cartoon robot with a round body and glowing eyes, kid-friendly, metallic blue and silver, simple background, 3D render style",
    "a magical cartoon unicorn with rainbow mane, kid-friendly, sparkly, pastel colors, simple background, 3D render style",
    "a happy cartoon penguin wearing a tiny scarf, kid-friendly, black and white with blue accents, simple background, 3D render style",
    "a cheerful cartoon dragon with tiny wings, kid-friendly, green and purple, simple background, 3D render style",
    "a fluffy cartoon bunny with floppy ears, kid-friendly, white and pink, simple background, 3D render style",
    "a cool cartoon fox wearing sunglasses, kid-friendly, orange and white, simple background, 3D render style",
]

# ─── COMFYUI API WORKFLOW (from exported API format) ──────────────────
FLUX_WORKFLOW = {
    "6": {
        "inputs": {
            "text": "PROMPT_PLACEHOLDER",
            "clip": ["38", 0]
        },
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "Prompt"}
    },
    "8": {
        "inputs": {
            "samples": ["13", 0],
            "vae": ["10", 0]
        },
        "class_type": "VAEDecode",
        "_meta": {"title": "VAE Decode"}
    },
    "9": {
        "inputs": {
            "filename_prefix": "character",
            "images": ["8", 0]
        },
        "class_type": "SaveImage",
        "_meta": {"title": "Save Image"}
    },
    "10": {
        "inputs": {
            "vae_name": "flux2-vae.safetensors"
        },
        "class_type": "VAELoader",
        "_meta": {"title": "Load VAE"}
    },
    "13": {
        "inputs": {
            "noise": ["25", 0],
            "guider": ["22", 0],
            "sampler": ["16", 0],
            "sigmas": ["48", 0],
            "latent_image": ["47", 0]
        },
        "class_type": "SamplerCustomAdvanced",
        "_meta": {"title": "SamplerCustomAdvanced"}
    },
    "16": {
        "inputs": {
            "sampler_name": "euler"
        },
        "class_type": "KSamplerSelect",
        "_meta": {"title": "KSamplerSelect"}
    },
    "22": {
        "inputs": {
            "model": ["52", 0],
            "conditioning": ["26", 0]
        },
        "class_type": "BasicGuider",
        "_meta": {"title": "BasicGuider"}
    },
    "25": {
        "inputs": {
            "noise_seed": 42
        },
        "class_type": "RandomNoise",
        "_meta": {"title": "RandomNoise"}
    },
    "26": {
        "inputs": {
            "guidance": 4,
            "conditioning": ["6", 0]
        },
        "class_type": "FluxGuidance",
        "_meta": {"title": "FluxGuidance"}
    },
    "38": {
        "inputs": {
            "clip_name": "qwen_3_4b.safetensors",
            "type": "flux2",
            "device": "default"
        },
        "class_type": "CLIPLoader",
        "_meta": {"title": "Load CLIP"}
    },
    "47": {
        "inputs": {
            "width": 512,
            "height": 512,
            "batch_size": 1
        },
        "class_type": "EmptySD3LatentImage",
        "_meta": {"title": "EmptySD3LatentImage"}
    },
    "48": {
        "inputs": {
            "scheduler": "simple",
            "steps": 4,
            "denoise": 1,
            "model": ["52", 0]
        },
        "class_type": "BasicScheduler",
        "_meta": {"title": "BasicScheduler"}
    },
    "52": {
        "inputs": {
            "unet_name": "flux-2-klein-4b-Q5_K_M.gguf"
        },
        "class_type": "UnetLoaderGGUF",
        "_meta": {"title": "Unet Loader (GGUF)"}
    }
}


# ─── SAFETY FILTER ────────────────────────────────────────────────────
def is_safe(text: str) -> bool:
    """Check if comment is kid-safe using blocklist."""
    lower = text.lower()
    for word in BLOCKED_WORDS:
        if word in lower:
            return False
    return True


# ─── ACESTEP MUSIC GENERATION ────────────────────────────────────────
def generate_song(prompt: str, lyrics: str, duration: int = 60) -> str:
    """Generate a song via ACE-Step API. Returns path to audio file."""
    payload = json.dumps({
        "task_type": "generate_music",
        "prompt": prompt,
        "lyrics": lyrics,
        "audio_duration": duration,
        "vocal_language": "en"
    }).encode()

    req = urllib.request.Request(
        f"{ACESTEP_URL}/release_task",
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    resp = json.loads(urllib.request.urlopen(req).read())
    task_id = resp.get("task_id")
    if not task_id:
        raise RuntimeError(f"ACE-Step failed to create task: {resp}")

    # Poll for result
    while True:
        poll_payload = json.dumps({"task_id": task_id}).encode()
        poll_req = urllib.request.Request(
            f"{ACESTEP_URL}/query_result",
            data=poll_payload,
            headers={"Content-Type": "application/json"}
        )
        result = json.loads(urllib.request.urlopen(poll_req).read())
        status = result.get("status")
        if status == "completed":
            audio_url = result.get("audio_url") or result.get("result", {}).get("audio_url")
            if audio_url:
                # Download audio
                out_path = f"{OUTPUT_DIR}/song_{task_id}.wav"
                if audio_url.startswith("http"):
                    urllib.request.urlretrieve(audio_url, out_path)
                else:
                    # Local path
                    import shutil
                    shutil.copy(audio_url, out_path)
                return out_path
            # Check if result has file path directly
            audio_path = result.get("result", {}).get("audio_path")
            if audio_path:
                return audio_path
            raise RuntimeError(f"No audio in completed result: {result}")
        elif status == "failed":
            raise RuntimeError(f"ACE-Step task failed: {result}")
        time.sleep(1)


# ─── COMFYUI IMAGE GENERATION ────────────────────────────────────────
def generate_character_image(prompt: str) -> str:
    """Generate character image via ComfyUI API. Returns path to image."""
    workflow = json.loads(json.dumps(FLUX_WORKFLOW))
    workflow["6"]["inputs"]["text"] = prompt
    workflow["25"]["inputs"]["noise_seed"] = random.randint(0, 2**32)
    workflow["9"]["inputs"]["filename_prefix"] = f"char_{uuid.uuid4().hex[:8]}"

    # Queue prompt
    payload = json.dumps({"prompt": workflow}).encode()
    req = urllib.request.Request(
        f"{COMFYUI_URL}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    resp = json.loads(urllib.request.urlopen(req).read())
    prompt_id = resp["prompt_id"]

    # Poll for completion via history
    while True:
        hist_req = urllib.request.Request(f"{COMFYUI_URL}/history/{prompt_id}")
        hist = json.loads(urllib.request.urlopen(hist_req).read())
        if prompt_id in hist:
            outputs = hist[prompt_id].get("outputs", {})
            # Find SaveImage node output
            for node_id, node_out in outputs.items():
                if "images" in node_out:
                    img_info = node_out["images"][0]
                    filename = img_info["filename"]
                    subfolder = img_info.get("subfolder", "")
                    img_url = f"{COMFYUI_URL}/view?filename={filename}&subfolder={subfolder}&type=output"
                    out_path = f"{OUTPUT_DIR}/{filename}"
                    urllib.request.urlretrieve(img_url, out_path)
                    return out_path
            raise RuntimeError(f"No image output in history: {outputs}")
        time.sleep(1)


# ─── MUSETALK LIP SYNC ──────────────────────────────────────────────
def lipsync_video(audio_path: str, character_image: str) -> str:
    """Run MuseTalk to create lip-synced video. Returns path to video."""
    out_path = f"{OUTPUT_DIR}/video_{uuid.uuid4().hex[:8]}.mp4"

    cmd = [
        "python", "-m", "musetalk.inference",
        "--audio_path", audio_path,
        "--image_path", character_image,
        "--output_path", out_path,
        "--use_saved_coord",
    ]

    result = subprocess.run(
        cmd, cwd=MUSETALK_DIR, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"MuseTalk failed: {result.stderr}")
    return out_path


# ─── FFMPEG COMPOSITE ────────────────────────────────────────────────
def composite_video(video_path: str, viewer_name: str, song_title: str) -> str:
    """Add overlay text to video using ffmpeg."""
    out_path = video_path.replace(".mp4", "_final.mp4")
    text_top = f"Song by @{viewer_name}"
    text_bottom = song_title

    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", (
            f"drawtext=text='{text_top}':fontsize=24:fontcolor=white:"
            f"borderw=2:bordercolor=black:x=(w-tw)/2:y=h-80,"
            f"drawtext=text='{text_bottom}':fontsize=18:fontcolor=yellow:"
            f"borderw=1:bordercolor=black:x=(w-tw)/2:y=h-50"
        ),
        "-codec:a", "copy",
        out_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {result.stderr}")
    return out_path


# ─── LYRIC GENERATOR ─────────────────────────────────────────────────
def make_kid_lyrics(comment: str) -> tuple:
    """Convert a comment into kid-friendly lyrics + music prompt.
    Returns (music_prompt, lyrics_text)
    """
    # Simple template-based approach — no external LLM needed
    comment_clean = comment.strip()[:100]
    music_prompt = (
        f"happy upbeat kids pop song, female vocals, cheerful, "
        f"fun melody, English, about {comment_clean}"
    )
    lyrics = (
        f"[Verse 1]\n"
        f"{comment_clean}, {comment_clean}!\n"
        f"Let's sing about it all day long!\n"
        f"Having fun with everyone!\n"
        f"\n"
        f"[Chorus]\n"
        f"{comment_clean}!\n"
        f"{comment_clean}!\n"
        f"La la la, sing along!\n"
        f"This is our happy song!\n"
    )
    return music_prompt, lyrics


# ─── MAIN PIPELINE ───────────────────────────────────────────────────
def process_comment(comment: str, viewer_name: str) -> str:
    """Full pipeline: comment → song → character → lip-sync → video."""
    print(f"[PIPELINE] Processing: '{comment}' from @{viewer_name}")

    # 1. Safety check
    if not is_safe(comment):
        print(f"[SAFETY] Blocked: '{comment}'")
        return None

    # 2. Generate lyrics
    music_prompt, lyrics = make_kid_lyrics(comment)
    print(f"[LYRICS] Generated lyrics for: {comment[:50]}")

    # 3. Pick a random character style
    char_prompt = random.choice(CHARACTER_STYLES)
    print(f"[CHAR] Generating character image...")

    # 4. Generate character image (Flux via ComfyUI)
    char_image = generate_character_image(char_prompt)
    print(f"[CHAR] Image saved: {char_image}")

    # 5. Generate song (ACE-Step)
    print(f"[SONG] Generating song...")
    song_path = generate_song(music_prompt, lyrics, duration=30)
    print(f"[SONG] Audio saved: {song_path}")

    # 6. Lip-sync (MuseTalk)
    print(f"[LIPSYNC] Creating lip-synced video...")
    video_path = lipsync_video(song_path, char_image)
    print(f"[LIPSYNC] Video saved: {video_path}")

    # 7. Composite with overlay
    print(f"[COMPOSITE] Adding overlays...")
    final_path = composite_video(video_path, viewer_name, comment[:40])
    print(f"[DONE] Final video: {final_path}")

    return final_path


# ─── YOUTUBE CHAT LISTENER (pytchat) ─────────────────────────────────
def start_chat_listener(video_id: str):
    """Listen to YouTube Live Chat and process comments."""
    try:
        import pytchat
    except ImportError:
        print("Installing pytchat...")
        subprocess.run(["pip", "install", "pytchat"], check=True)
        import pytchat

    print(f"[CHAT] Connecting to YouTube Live: {video_id}")
    chat = pytchat.create(video_id=video_id)

    queue = []
    while chat.is_alive():
        for c in chat.get().sync_items():
            msg = c.message.strip()
            name = c.author.name
            if len(msg) < 3:
                continue
            if len(queue) >= QUEUE_MAX:
                print(f"[QUEUE] Full, skipping: {msg[:30]}")
                continue
            queue.append((msg, name))
            print(f"[QUEUE] Added: '{msg[:30]}' by @{name} (queue: {len(queue)})")

        # Process next in queue
        if queue:
            comment, viewer = queue.pop(0)
            try:
                result = process_comment(comment, viewer)
                if result:
                    print(f"[STREAM] Ready to play: {result}")
            except Exception as e:
                print(f"[ERROR] Pipeline failed: {e}")


# ─── TEST MODE ────────────────────────────────────────────────────────
def test_pipeline(comment="dancing in the rain", viewer="TestUser"):
    """Run the pipeline with a test comment."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHARACTERS_DIR, exist_ok=True)
    result = process_comment(comment, viewer)
    if result:
        print(f"\nTest complete! Video at: {result}")
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        comment = sys.argv[2] if len(sys.argv) > 2 else "jumping in puddles"
        test_pipeline(comment)
    elif len(sys.argv) > 1:
        # YouTube video ID
        start_chat_listener(sys.argv[1])
    else:
        print("Usage:")
        print("  python orchestrator.py test [comment]  - Test pipeline")
        print("  python orchestrator.py VIDEO_ID         - Start live")
