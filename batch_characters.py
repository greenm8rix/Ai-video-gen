import json, urllib.request, time, random, sys

COMFYUI_URL = "http://localhost:8188"
OUT_DIR = "/opt/pipeline/characters"

CHARACTERS = [
    "a cheerful little boy with curly red hair and freckles",
    "a happy little girl with long braids and a big smile",
    "a cool kid with spiky blue hair and a denim jacket",
    "a cute toddler girl with pigtails and rosy cheeks",
    "a grinning boy with a backwards baseball cap",
    "a girl with big round glasses and a polka dot dress",
    "a boy dressed as a pirate with an eyepatch and bandana",
    "a girl dressed as a princess with a tiara and sparkly dress",
    "a kid in a dinosaur onesie costume",
    "a boy in a superhero cape with a lightning bolt logo",
    "a girl with fairy wings and a magic wand",
    "a kid with a giant afro and colorful headband",
    "a girl in a tutu doing a ballet pose",
    "a boy in a astronaut suit with a fishbowl helmet",
    "a kid dressed as a wizard with a star-covered robe",
    "a cheerful girl with short pink bob haircut",
    "a boy with a mohawk wearing punk rock clothes",
    "a girl in overalls and rain boots splashing",
    "a kid wearing a chef hat and apron",
    "a boy in a karate gi with a white belt",
    "a girl dressed as a cowgirl with a hat and lasso",
    "a kid in a clown outfit with a red nose",
    "a boy wearing a Viking helmet with tiny horns",
    "a girl with butterfly face paint",
    "a kid in a robot costume made of cardboard boxes",
    "a happy boy with gap teeth and a striped shirt",
    "a girl wearing a flower crown in a meadow",
    "a kid in a bear hoodie with ears",
    "a boy dressed as a ninja in all black",
    "a girl in a mermaid costume with scales",
    "a kid wearing a lion mane hoodie roaring",
    "a boy with messy blonde hair eating ice cream",
    "a girl in a lab coat with safety goggles like a scientist",
    "a kid dressed as an elf with pointy ears",
    "a boy in a firefighter helmet and jacket",
    "a girl with rainbow streaks in her hair",
    "a kid in a bumblebee costume with antennae",
    "a boy dressed as a rock star with a tiny guitar",
    "a girl in a ladybug costume with spots",
    "a kid wearing a crown and royal cape",
    "a happy boy with a gap-tooth smile wearing suspenders",
    "a girl dressed as a cat with whiskers painted on",
    "a kid in a frog costume jumping",
    "a boy in a race car driver jumpsuit with a helmet",
    "a girl dressed as wonder woman with a gold tiara",
    "a kid in a panda hoodie with black and white",
    "a boy wearing a top hat like a magician",
    "a girl in a sunflower costume",
    "a kid dressed as a little sailor with a white hat",
    "a boy in a dragon costume breathing pretend fire",
]

EXPRESSIONS = [
    "singing happily with mouth open",
    "laughing with eyes closed",
    "singing into a microphone",
    "dancing and singing joyfully",
    "clapping hands and singing",
]

BACKGROUNDS = [
    "colorful stage with spotlights",
    "rainbow confetti background",
    "bright blue sky with clouds",
    "party balloons background",
    "starry night with sparkles",
]

WORKFLOW = {
    "6": {"inputs": {"text": "PLACEHOLDER", "clip": ["38", 0]}, "class_type": "CLIPTextEncode", "_meta": {"title": "Prompt"}},
    "8": {"inputs": {"samples": ["13", 0], "vae": ["10", 0]}, "class_type": "VAEDecode", "_meta": {"title": "VAE Decode"}},
    "9": {"inputs": {"filename_prefix": "char", "images": ["8", 0]}, "class_type": "SaveImage", "_meta": {"title": "Save Image"}},
    "10": {"inputs": {"vae_name": "flux2-vae.safetensors"}, "class_type": "VAELoader", "_meta": {"title": "Load VAE"}},
    "13": {"inputs": {"noise": ["25", 0], "guider": ["22", 0], "sampler": ["16", 0], "sigmas": ["48", 0], "latent_image": ["47", 0]}, "class_type": "SamplerCustomAdvanced", "_meta": {"title": "SamplerCustomAdvanced"}},
    "16": {"inputs": {"sampler_name": "euler"}, "class_type": "KSamplerSelect", "_meta": {"title": "KSamplerSelect"}},
    "22": {"inputs": {"model": ["52", 0], "conditioning": ["26", 0]}, "class_type": "BasicGuider", "_meta": {"title": "BasicGuider"}},
    "25": {"inputs": {"noise_seed": 42}, "class_type": "RandomNoise", "_meta": {"title": "RandomNoise"}},
    "26": {"inputs": {"guidance": 4, "conditioning": ["6", 0]}, "class_type": "FluxGuidance", "_meta": {"title": "FluxGuidance"}},
    "38": {"inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "default"}, "class_type": "CLIPLoader", "_meta": {"title": "Load CLIP"}},
    "47": {"inputs": {"width": 512, "height": 512, "batch_size": 1}, "class_type": "EmptySD3LatentImage", "_meta": {"title": "EmptySD3LatentImage"}},
    "48": {"inputs": {"scheduler": "simple", "steps": 4, "denoise": 1, "model": ["52", 0]}, "class_type": "BasicScheduler", "_meta": {"title": "BasicScheduler"}},
    "52": {"inputs": {"unet_name": "flux-2-klein-4b-Q5_K_M.gguf"}, "class_type": "UnetLoaderGGUF", "_meta": {"title": "Unet Loader (GGUF)"}}
}

def generate(prompt, prefix, seed):
    w = json.loads(json.dumps(WORKFLOW))
    w["6"]["inputs"]["text"] = prompt
    w["25"]["inputs"]["noise_seed"] = seed
    w["9"]["inputs"]["filename_prefix"] = prefix
    payload = json.dumps({"prompt": w}).encode()
    req = urllib.request.Request(f"{COMFYUI_URL}/prompt", data=payload, headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req).read())
    pid = resp["prompt_id"]
    while True:
        hr = urllib.request.Request(f"{COMFYUI_URL}/history/{pid}")
        h = json.loads(urllib.request.urlopen(hr).read())
        if pid in h:
            status = h[pid].get("status", {})
            if status.get("status_str") == "error":
                msgs = status.get("messages", [])
                raise RuntimeError(f"ComfyUI error: {msgs}")
            for nid, nout in h[pid].get("outputs", {}).items():
                if "images" in nout:
                    img = nout["images"][0]
                    fn = img["filename"]
                    sf = img.get("subfolder", "")
                    url = f"{COMFYUI_URL}/view?filename={fn}&subfolder={sf}&type=output"
                    dst = f"{OUT_DIR}/{prefix}.png"
                    urllib.request.urlretrieve(url, dst)
                    return dst
            return None
        time.sleep(0.5)

count = 0
total = 100
for i in range(total):
    char = CHARACTERS[i % len(CHARACTERS)]
    expr = EXPRESSIONS[i % len(EXPRESSIONS)]
    bg = BACKGROUNDS[i % len(BACKGROUNDS)]
    prompt = f"3D Pixar style portrait of {char}, {expr}, {bg}, kid-friendly, bright vibrant colors, cute, high quality, front facing"
    prefix = f"char_{i:03d}"
    seed = random.randint(0, 2**32)
    try:
        path = generate(prompt, prefix, seed)
        count += 1
        elapsed = ""
        print(f"[{count}/{total}] {prefix} done")
        sys.stdout.flush()
    except Exception as e:
        print(f"[FAIL] {prefix}: {e}")
        sys.stdout.flush()

print(f"\nDone! Generated {count}/{total} characters in {OUT_DIR}")
