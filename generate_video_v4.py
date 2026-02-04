#!/usr/bin/env python3
"""Kids Music Video Generator v4 - with visual scene descriptions"""
import requests, json, time, subprocess, os, re, sys, urllib.parse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ACESTEP_URL = "http://127.0.0.1:8001"
COMFYUI_URL = "http://127.0.0.1:8188"
OUTPUT_DIR = "/opt/pipeline/output"
COMFYUI_OUTPUT = "/opt/ComfyUI/output"
CHAR_STYLE = "Pixar 3D animated character, cute kids cartoon style, colorful, bright lighting, happy mood, "
QWEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_qwen_model = None
_qwen_tokenizer = None

def load_qwen():
    global _qwen_model, _qwen_tokenizer
    if _qwen_model is None:
        print("  Loading Qwen2.5-0.5B...")
        _qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
        _qwen_model = AutoModelForCausalLM.from_pretrained(QWEN_MODEL, torch_dtype=torch.float16, trust_remote_code=True)
        _qwen_model.eval()
    return _qwen_model, _qwen_tokenizer

def unload_qwen():
    global _qwen_model, _qwen_tokenizer
    if _qwen_model is not None:
        del _qwen_model
        del _qwen_tokenizer
        _qwen_model = None
        _qwen_tokenizer = None
        torch.cuda.empty_cache()

def generate_lyrics(topic):
    model, tokenizer = load_qwen()
    prompt = f"Write fun kids song lyrics about: {topic}\nFormat: [Verse 1], [Chorus], [Verse 2], [Chorus]\n2-4 lines per section, simple English words, happy mood.\nLyrics:"
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=250, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.1)
    result = tokenizer.decode(out[0], skip_special_tokens=True)
    if "Lyrics:" in result:
        result = result.split("Lyrics:")[-1].strip()
    return result

def lyrics_to_visual_scenes(lyrics, topic, duration_sec):
    """Convert lyrics to visual scene descriptions using Qwen."""
    model, tokenizer = load_qwen()

    # Split lyrics into sections
    sections = re.split(r"\[(?:Verse|Chorus|Bridge|Outro|Intro)[^\]]*\]", lyrics)
    sections = [s.strip() for s in sections if s.strip() and len(s.strip()) > 10]

    if not sections:
        sections = [lyrics[:200]] if lyrics else ["Happy characters celebrating"]

    num_scenes = min(len(sections), max(3, int(duration_sec / 10)))
    sections = sections[:num_scenes]

    print(f"[SCENES] Converting {len(sections)} lyric sections to visual descriptions...")
    visual_scenes = []

    for i, lyric_chunk in enumerate(sections):
        prompt = f"""Convert this song lyric into a visual scene description for a kids cartoon image.
Topic: {topic}
Lyric: {lyric_chunk[:100]}

Write ONE scene description (15-25 words): cute animated character doing an action in a setting.
No text or words visible. Just describe what we SEE visually.
Scene:"""

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=50, do_sample=True, temperature=0.8, top_p=0.9)
        result = tokenizer.decode(out[0], skip_special_tokens=True)

        # Extract scene description
        if "Scene:" in result:
            scene = result.split("Scene:")[-1].strip().split("\n")[0]
        else:
            scene = result.strip().split("\n")[-1]

        # Clean up
        scene = scene.replace('"', '').replace("'", "").strip()
        if len(scene) < 15:
            scene = f"A cute {topic} character dancing joyfully in a colorful scene"

        visual_scenes.append(scene[:150])
        print(f"  {i+1}. {scene[:70]}...")

    return visual_scenes

def get_vram():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    return r.stdout.strip()

def kill_all_gpu():
    subprocess.run("pkill -f ComfyUI/main.py 2>/dev/null || true", shell=True)
    subprocess.run("pkill -f acestep 2>/dev/null || true", shell=True)
    time.sleep(3)

def start_acestep():
    print("  Starting ACE-Step...")
    env = os.environ.copy()
    env["PATH"] = "/root/.local/bin:" + env.get("PATH", "")
    subprocess.Popen(["bash", "-c", "cd /opt/ACE-Step-1.5 && ACESTEP_DEVICE=cuda ACESTEP_LM_BACKEND=pt ACESTEP_LM_MODEL_PATH=acestep-5Hz-lm-1.7B uv run acestep-api"],
        stdout=open("/tmp/acestep.log", "w"), stderr=subprocess.STDOUT, env=env)
    for i in range(60):
        time.sleep(3)
        try:
            if requests.get(f"{ACESTEP_URL}/docs", timeout=2).status_code == 200:
                print(f"  ACE-Step ready! VRAM: {get_vram()}")
                return True
        except: pass
    return False

def start_comfyui():
    print("  Starting ComfyUI...")
    subprocess.Popen(["python3", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--dont-print-server"],
        cwd="/opt/ComfyUI", stdout=open("/tmp/comfyui.log", "w"), stderr=subprocess.STDOUT)
    for i in range(60):
        time.sleep(2)
        try:
            if requests.get(f"{COMFYUI_URL}/system_stats", timeout=2).status_code == 200:
                print(f"  ComfyUI ready! VRAM: {get_vram()}")
                return True
        except: pass
    return False

def generate_song(prompt, lyrics, duration=60):
    print(f"[SONG] {prompt[:50]}...")
    payload = {"prompt": prompt, "lyrics": lyrics, "audio_duration": duration, "thinking": True, "bpm": 130, "vocal_language": "en"}
    resp = requests.post(f"{ACESTEP_URL}/release_task", json=payload)
    task_id = resp.json()["data"]["task_id"]
    while True:
        time.sleep(5)
        result = requests.post(f"{ACESTEP_URL}/query_result", json={"task_id_list": [task_id]}).json()
        task_data = result["data"][0]
        if task_data["status"] == 1:
            r = json.loads(task_data["result"])[0]
            audio_url = r["file"]
            audio_file = urllib.parse.unquote(audio_url.split("path=")[-1]) if "path=" in audio_url else audio_url
            metas = r.get("metas", {})
            print(f"  Done! BPM: {metas.get('bpm')}, Duration: {metas.get('duration')}s")
            return {"audio_file": audio_file, "lyrics": r.get("lyrics", lyrics), "duration": metas.get("duration", duration)}
        elif task_data["status"] == 2:
            return None

def generate_images(scenes):
    print(f"[IMAGES] {len(scenes)} scenes at 1920x1080...")
    image_files = []
    for i, scene_text in enumerate(scenes):
        workflow = {"prompt": {
            "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux-2-klein-4b-Q5_K_M.gguf"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": CHAR_STYLE + scene_text}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 1920, "height": 1080, "batch_size": 1}},
            "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["4", 0], "latent_image": ["5", 0], "seed": 42 + i, "control_after_generate": "fixed", "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
            "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
            "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": f"scene_{i:03d}"}}
        }}
        resp = requests.post(f"{COMFYUI_URL}/prompt", json=workflow)
        result = resp.json()
        if "error" in result and result["error"]: continue
        prompt_id = result["prompt_id"]
        print(f"  Scene {i+1}/{len(scenes)}...", end=" ")
        while True:
            time.sleep(2)
            try:
                hist = requests.get(f"{COMFYUI_URL}/history/{prompt_id}").json()
                if prompt_id in hist:
                    entry = hist[prompt_id]
                    if entry.get("status", {}).get("status_str") == "success":
                        imgs = entry.get("outputs", {}).get("8", {}).get("images", [])
                        if imgs:
                            image_files.append(os.path.join(COMFYUI_OUTPUT, imgs[0]["filename"]))
                            print("done")
                        break
            except: pass
    return image_files

def create_video(audio_file, image_files, output_name="kids_music_video"):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    probe = subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", audio_file], capture_output=True, text=True)
    audio_duration = float(probe.stdout.strip()) if probe.stdout.strip() else 60.0
    secs_per_image = audio_duration / len(image_files)
    concat_file = os.path.join(OUTPUT_DIR, "concat.txt")
    with open(concat_file, "w") as f:
        for img in image_files:
            f.write(f"file '{img}'\nduration {secs_per_image}\n")
        f.write(f"file '{image_files[-1]}'\n")
    output_path = os.path.join(OUTPUT_DIR, f"{output_name}.mp4")
    result = subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_file, "-i", audio_file, "-vf", "scale=1920:1080,format=yuv420p", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", output_path], capture_output=True, text=True)
    if result.returncode == 0:
        print(f"  Video: {output_path} ({os.path.getsize(output_path)/(1024*1024):.1f} MB)")
        return output_path
    return None

def main():
    topic = sys.argv[1] if len(sys.argv) > 1 else "dinosaurs eating pizza at a party"
    duration = int(sys.argv[2]) if len(sys.argv) > 2 else 30

    print("=" * 60)
    print("KIDS MUSIC VIDEO GENERATOR v4")
    print("=" * 60)

    print(f"\n[1/6] Generating lyrics for: {topic}")
    lyrics = generate_lyrics(topic)
    print(f"  Lyrics:\n{lyrics[:200]}...")

    print(f"\n[2/6] Converting lyrics to visual scenes...")
    scenes = lyrics_to_visual_scenes(lyrics, topic, duration)

    unload_qwen()  # Free VRAM for ACE-Step

    print(f"\n[3/6] Starting ACE-Step...")
    kill_all_gpu()
    if not start_acestep(): return print("FATAL: ACE-Step failed")

    style_prompt = "A fun upbeat kids pop song, cheerful children vocals, catchy melody, happy vibes"
    song = generate_song(style_prompt, lyrics, duration)
    if not song: return print("FATAL: Song failed")

    print(f"\n[4/6] Swapping to ComfyUI...")
    subprocess.run("pkill -f acestep 2>/dev/null || true", shell=True)
    time.sleep(3)
    if not start_comfyui(): return print("FATAL: ComfyUI failed")

    image_files = generate_images(scenes)
    if not image_files: return print("FATAL: No images")

    print(f"\n[5/6] Creating video...")
    subprocess.run("pkill -f ComfyUI/main.py 2>/dev/null || true", shell=True)
    time.sleep(2)
    video = create_video(song["audio_file"], image_files)

    if video:
        print("\n" + "=" * 60)
        print(f"SUCCESS! Video: {video}")
        print(f"Audio: {song['audio_file']}")
        print(f"Images: {len(image_files)}")
        print("=" * 60)

if __name__ == "__main__":
    main()
