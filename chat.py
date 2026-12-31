# pip install "transformers>=5.27.0" accelerate torch torchaudio "minicpmo-utils>=2.0.5"
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "openbmb/MiniCPM-o-5_5",
    trust_remote_code=True,
    attn_implementation="sdpa",
    dtype=torch.bfloat16,
    init_vision=True,
    init_audio=False,
    init_tts=False,
).eval().cuda()

while True:
    q = input("Aap: ").strip()
    if q.lower() in ("", "exit"):
        break
    msgs = [{"role": "user", "content": [q]}]
    print("AI:", model.chat(msgs=msgs, use_tts_template=False, enable_thinking=False))
