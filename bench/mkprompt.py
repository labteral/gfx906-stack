# mkprompt.py -> /work/prompt_{8k,16k,32k}.tok: long ChatML prompts (Strata's own docs + a question) tokenized with Strata's
# reference tokenizer, for the prefill tests.  Runs in a container with the Strata source at /src and the bench dir at /work.
# Env: MODEL (GGUF with the tokenizer, container path)
import os, sys, pathlib
sys.path.insert(0, "/src/terminal/tools")
from strata_tokenizer import Tokenizer
tok = Tokenizer.from_gguf(os.environ.get("MODEL", "/models/Qwen4-35B-A3B-UD-IQ4_XS/trunk40.gguf"))
docs = sorted(pathlib.Path("/src/docs").glob("*.md"))
text = ""
for d in docs:
    text += "\n\n# File: " + d.name + "\n" + d.read_text(errors="replace")
body = tok.encode(text)
q = "\n\nQuestion: Based on the documentation above, summarize in a few sentences how Strata runs on AMD gfx906 cards and what differs from the CUDA build."
for n in (8192, 16384, 32768):
    pre = tok.encode("<|im_start|>user\nRead this documentation carefully.\n", parse_special=True)
    post = tok.encode(q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)
    ids = pre + body[: n - len(pre) - len(post)] + post
    pathlib.Path(f"/work/prompt_{n//1024}k.tok").write_text(",".join(map(str, ids)))
    print(n, len(ids), tok.decode(post)[:60].replace("\n","|"))
print("specials", tok.encode("<|im_start|><|im_end|>", parse_special=True))
