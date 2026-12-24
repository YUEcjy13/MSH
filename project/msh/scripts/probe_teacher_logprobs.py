"""Check whether the teacher endpoint returns token logprobs (P0-1 prerequisite)."""
import os
from msh.config import load_env
load_env()
from openai import OpenAI
import httpx
c=OpenAI(api_key=os.environ["ARK_API_KEY"], base_url=os.environ["ARK_BASE_URL"],
         http_client=httpx.Client(timeout=60), max_retries=0)
try:
    r=c.chat.completions.create(model=os.environ["TEACHER_MODEL"],
        messages=[{"role":"user","content":"Reply with: OK"}],
        max_tokens=8, logprobs=True, top_logprobs=0)
    lp=getattr(r.choices[0], "logprobs", None)
    print("SUPPORTED", lp is not None, None if lp is None else len(lp.content or []))
except Exception as e:
    print("UNSUPPORTED", repr(e)[:300])
