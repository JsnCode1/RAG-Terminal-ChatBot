from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

import os
import shutil
from dotenv import load_dotenv
import time 

#import logging
from rag.logger import get_logger
logger = get_logger("generation")

load_dotenv()

GENERATION_MODEL = os.getenv("GENERATION_MODEL", "meta-llama/Llama-3.2-3B-Instruct")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "512"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "1"))

# detect device — MPS for Apple Silicon, CUDA for Nvidia, else CPU
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

logger.info(f"Loading generation model: {GENERATION_MODEL} on {DEVICE}")
logger.info("Generation model ready")
print(f"Loading generation model: {GENERATION_MODEL}")
print(f"Device: {DEVICE}")
print("This may take a few minutes on first run...")

tokenizer = AutoTokenizer.from_pretrained(
    GENERATION_MODEL,
    clean_up_tokenization_spaces=False
)
model = AutoModelForCausalLM.from_pretrained(
    GENERATION_MODEL,
    torch_dtype=torch.float16 if DEVICE != "cpu" else torch.float32,
)
model = model.to(DEVICE)
model.eval()
print("Generation model ready")


def generate_answer(prompt: str, use_context_only: bool = True) -> str:
    start = time.time()
    """
    Generate an answer from the LLM.
    If use_context_only=True, tells model to use only provided context (RAG mode).
    If use_context_only=False, allows general knowledge (fallback mode).
    """
    system_prompt = "You answer using only provided context." if use_context_only else "You are a helpful assistant. Answer the user's question helpfully and accurately."
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    logger.debug(f"Generated {len(outputs[0])} tokens in {time.time()-start:.2f}s")

    return tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    ).strip()