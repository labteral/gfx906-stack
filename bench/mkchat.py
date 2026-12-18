# mkchat.py -> /work/chat7.txt: the 7 chat prompts of serve_chat.sh (first = warm-up), ChatML with thinking off, one
# comma-separated token-ID line each, tokenized with Strata's reference tokenizer.  Runs in a container with the Strata
# source at /src and the bench dir at /work.  Env: MODEL (GGUF with the tokenizer, container path)
import os, sys, pathlib
sys.path.insert(0, "/src/terminal/tools")
from strata_tokenizer import Tokenizer
tok = Tokenizer.from_gguf(os.environ.get("MODEL", "/models/Qwen4-35B-A3B-UD-IQ4_XS/trunk40.gguf"))
P = ["Say hello.",
     "Write a Python function that parses an ISO-8601 duration string into seconds, with tests.",
     "Explain the difference between optimistic and pessimistic locking in databases, with examples.",
     "Write a bash script that rotates log files older than 7 days and compresses them.",
     "Describe how a B-tree index works and why it is used in databases.",
     "Write a TypeScript function that debounces another function, with types and a short usage example.",
     "Summarize the causes and consequences of the 2008 financial crisis in a few paragraphs."]
out = []
for p in P:
    ids = tok.encode("<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)
    out.append(",".join(map(str, ids)))
pathlib.Path("/work/chat7.txt").write_text("\n".join(out) + "\n")
print([len(o.split(",")) for o in out])
