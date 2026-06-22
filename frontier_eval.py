# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import os
import re
import io
import csv
import json
import time
import base64
import argparse
import math
from dataclasses import dataclass

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

LETTERS = ["A", "B", "C", "D", "E"]
LETTER2IDX = {L: i for i, L in enumerate(LETTERS)}

# ──────────────────────────────────────────────────────────────────────────
# Pinned model versions  (verified June 2026)
# Record the EXACT string in the report — these update over time.
# ──────────────────────────────────────────────────────────────────────────
MODEL_STRINGS = {
    "claude": "claude-fable-5",                # newest flagship, Mythos-class (prev: claude-opus-4-8); vision supported, adaptive thinking always on
    "gpt":    "gpt-5",                         # Responses API, vision + reasoning
    "gemini": "gemini-3.5-flash",              # Gemini 3.5 Flash GA (vision; 3.5 Pro not API yet)
}

# ──────────────────────────────────────────────────────────────────────────
# Shared prompt — identical across all three providers for a fair comparison.
# Image + 5 captions only. Reasoning allowed in <think>, final letter in <answer>.
# ──────────────────────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """This image is a cartoon from The New Yorker Cartoon Caption Contest. \
Below are five candidate captions labeled A through E. Exactly one of them is the \
caption that was actually paired with this cartoon; the other four are distractors \
from other cartoons.

Choose the single caption that best matches THIS cartoon.

A) {A}
B) {B}
C) {C}
D) {D}
E) {E}

Give exactly ONE sentence of reasoning inside <think></think>, then your final \
choice as a single letter inside <answer></answer>, e.g. <think>The dog is clearly \
in charge, which fits caption C.</think><answer>C</answer>."""


# ──────────────────────────────────────────────────────────────────────────
# CoT prompt — structured humor-reasoning scaffold adapted from Cao & Young
# (CS231N 2024), Fig. 5. They used describe->enumerate-uncanny->reason for
# caption GENERATION; we repurpose the same scaffold for SELECTION: ground the
# scene, name what is absurd, then judge which candidate best exploits it. The
# question is whether explicit structured reasoning beats direct matching on a
# model with headroom (Cao & Young found their CoT *lost* to 5-shot for
# generation, so a null result is itself informative).
# ──────────────────────────────────────────────────────────────────────────
PROMPT_TEMPLATE_COT = """This image is a cartoon from The New Yorker Cartoon Caption Contest. \
Below are five candidate captions labeled A through E. Exactly one was actually paired \
with this cartoon; the other four are distractors from other cartoons.

Work through these steps before answering:
1. Describe the cartoon objectively in 1-2 sentences: who/what is depicted and the setting.
2. List the uncanny or absurd elements — what is unexpected about this scene, and why a \
caption could play off it.
3. For each caption A-E, judge in a few words how well it exploits THIS cartoon's specific \
absurdity (a real winning caption presupposes the scene rather than literally describing it; \
distractors will feel generic or fit a different scene).

A) {A}
B) {B}
C) {C}
D) {D}
E) {E}

After your analysis, give your final choice as a single letter inside \
<answer></answer>, e.g. <answer>C</answer>."""

PROMPT_TEMPLATES = {"direct": PROMPT_TEMPLATE, "cot": PROMPT_TEMPLATE_COT}


# ──────────────────────────────────────────────────────────────────────────
# Robust answer parsing: prefer <answer>X</answer>, fall back to last lone letter
# ──────────────────────────────────────────────────────────────────────────
def parse_letter(text: str):
    if not text:
        return None
    m = re.search(r"<answer>\s*([ABCDE])\s*</answer>", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # fallback 1: "answer: X" / "the answer is X"
    m = re.search(r"answer\s*(?:is|:)?\s*([ABCDE])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # fallback 2: a lone letter near the end (last standalone A-E token)
    letters = re.findall(r"\b([ABCDE])\b", text)
    if letters:
        return letters[-1].upper()
    return None


# ──────────────────────────────────────────────────────────────────────────
# Image encoding: Hessel images are PIL; encode to base64 PNG (RGB)
# ──────────────────────────────────────────────────────────────────────────
def image_to_b64_png(img, max_side=None):
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    img = img.convert("RGB")
    if max_side:
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


def blank_cartoon_b64():
    """Solid gray 224×224 PNG — reused for --sanity blank."""
    return image_to_b64_png(Image.new("RGB", (224, 224), (128, 128, 128)))


# ──────────────────────────────────────────────────────────────────────────
# Few-shot context: fixed examples drawn from the TRAIN split (never test).
# Each example = downscaled image + 5 captions + the correct <answer>.
# The same set is reused across every item and every provider for control.
# ──────────────────────────────────────────────────────────────────────────
def build_fewshot(n_shots, seed=42, max_side=384):
    if n_shots <= 0:
        return []
    train = load_dataset("jmhessel/newyorker_caption_contest", "matching")["train"]
    train = train.shuffle(seed=seed).select(range(n_shots))
    shots = []
    for ex in train:
        shots.append({
            "image_b64": image_to_b64_png(ex["image"], max_side=max_side),
            "captions": ex["caption_choices"],
            "answer": ex["label"],
        })
    return shots


# ──────────────────────────────────────────────────────────────────────────
# Provider backends — each returns raw model text given (image_b64, captions)
# ──────────────────────────────────────────────────────────────────────────
def _should_retry_api_error(exc):
    """Backoff only helps transient failures — not quota/auth/bad-request errors."""
    msg = str(exc).lower()
    if any(k in msg for k in ("insufficient_quota", "invalid_api_key", "authentication")):
        return False
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        code = (body.get("error") or {}).get("code")
        if code in ("insufficient_quota", "invalid_api_key", "account_deactivated"):
            return False
    exc_name = type(exc).__name__
    if exc_name in ("AuthenticationError", "PermissionDeniedError", "BadRequestError"):
        return False
    return True


class ClaudeBackend:
    def __init__(self, model_string, fewshot=None, max_retries=5,
                 prompt_template=PROMPT_TEMPLATE, max_tokens=4096):
        # 4096 (was 1024): claude-fable-5's adaptive thinking is always on and
        # counts against max_tokens, so give headroom to avoid truncating <answer>.
        import anthropic
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model_string
        self.fewshot = fewshot or []
        self.max_retries = max_retries
        self.prompt_template = prompt_template
        self.max_tokens = max_tokens

    def _user_turn(self, image_b64, captions):
        prompt = self.prompt_template.format(**{L: captions[i] for i, L in enumerate(LETTERS)})
        return {"role": "user", "content": [
            {"type": "image", "source": {
                "type": "base64", "media_type": "image/png", "data": image_b64}},
            {"type": "text", "text": prompt},
        ]}

    def _build_messages(self, image_b64, captions):
        messages = []
        # few-shot: each example as a completed user->assistant exchange
        for shot in self.fewshot:
            messages.append(self._user_turn(shot["image_b64"], shot["captions"]))
            messages.append({"role": "assistant",
                             "content": f"<think>This caption best fits the cartoon.</think><answer>{shot['answer']}</answer>"})
        # the actual query
        messages.append(self._user_turn(image_b64, captions))
        return messages

    def call(self, image_b64, captions):
        messages = self._build_messages(image_b64, captions)
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                resp = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    messages=messages,
                )
                return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
            except Exception as e:
                if not _should_retry_api_error(e) or attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
        return None


class GPTBackend:
    """OpenAI Responses API backend — same prompt/few-shot/parse path as Claude."""
    def __init__(self, model_string, fewshot=None, max_retries=5,
                 prompt_template=PROMPT_TEMPLATE, max_tokens=4096,
                 reasoning_effort="low"):
        from openai import OpenAI
        self.client = OpenAI()  # reads OPENAI_API_KEY
        self.model = model_string
        self.fewshot = fewshot or []
        self.max_retries = max_retries
        self.prompt_template = prompt_template
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort  # minimal|low|medium|high

    def _assistant_reply(self, answer):
        return (
            f"<think>This caption best fits the cartoon.</think>"
            f"<answer>{answer}</answer>"
        )

    def _user_turn(self, image_b64, captions):
        prompt = self.prompt_template.format(**{L: captions[i] for i, L in enumerate(LETTERS)})
        return {
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{image_b64}",
                },
            ],
        }

    def _build_input(self, image_b64, captions):
        messages = []
        for shot in self.fewshot:
            messages.append(self._user_turn(shot["image_b64"], shot["captions"]))
            messages.append({
                "role": "assistant",
                "content": self._assistant_reply(shot["answer"]),
            })
        messages.append(self._user_turn(image_b64, captions))
        return messages

    @staticmethod
    def _extract_output_text(response):
        text = getattr(response, "output_text", None)
        if text:
            return text
        chunks = []
        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", None) != "message":
                continue
            for part in getattr(item, "content", []) or []:
                if getattr(part, "type", None) == "output_text":
                    chunks.append(getattr(part, "text", ""))
        return "".join(chunks)

    def call(self, image_b64, captions):
        messages = self._build_input(image_b64, captions)
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                resp = self.client.responses.create(
                    model=self.model,
                    input=messages,
                    reasoning={"effort": self.reasoning_effort},
                    max_output_tokens=self.max_tokens,
                )
                return self._extract_output_text(resp)
            except Exception as e:
                if not _should_retry_api_error(e) or attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
        return None


class GeminiBackend:
    """Google Gen AI SDK backend — same prompt/few-shot/parse path as Claude/GPT."""
    def __init__(self, model_string, fewshot=None, max_retries=5,
                 prompt_template=PROMPT_TEMPLATE, max_tokens=4096):
        from google import genai
        from google.genai import types
        self.client = genai.Client()  # reads GEMINI_API_KEY or GOOGLE_API_KEY
        self.types = types
        self.model = model_string
        self.fewshot = fewshot or []
        self.max_retries = max_retries
        self.prompt_template = prompt_template
        self.max_tokens = max_tokens

    def _assistant_reply(self, answer):
        return (
            f"<think>This caption best fits the cartoon.</think>"
            f"<answer>{answer}</answer>"
        )

    def _user_content(self, image_b64, captions):
        prompt = self.prompt_template.format(**{L: captions[i] for i, L in enumerate(LETTERS)})
        return self.types.Content(
            role="user",
            parts=[
                self.types.Part.from_text(text=prompt),
                self.types.Part.from_bytes(
                    data=base64.standard_b64decode(image_b64),
                    mime_type="image/png",
                ),
            ],
        )

    def _build_contents(self, image_b64, captions):
        contents = []
        for shot in self.fewshot:
            contents.append(self._user_content(shot["image_b64"], shot["captions"]))
            contents.append(self.types.Content(
                role="model",
                parts=[self.types.Part.from_text(text=self._assistant_reply(shot["answer"]))],
            ))
        contents.append(self._user_content(image_b64, captions))
        return contents

    def call(self, image_b64, captions):
        contents = self._build_contents(image_b64, captions)
        config = self.types.GenerateContentConfig(
            thinking_config=self.types.ThinkingConfig(
                thinking_level=self.types.ThinkingLevel.HIGH,
            ),
            max_output_tokens=self.max_tokens,
        )
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                return resp.text
            except Exception as e:
                if not _should_retry_api_error(e) or attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
        return None


BACKENDS = {"claude": ClaudeBackend, "gpt": GPTBackend, "gemini": GeminiBackend}


# ──────────────────────────────────────────────────────────────────────────
# Wilson 95% confidence interval for a binomial proportion
# ──────────────────────────────────────────────────────────────────────────
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (center - half, center + half)


# ──────────────────────────────────────────────────────────────────────────
# Main eval loop
# ──────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=list(BACKENDS), default="claude")
    ap.add_argument(
        "--model",
        default=None,
        help="override the provider's default model string "
             "(e.g. claude-opus-4-8 to re-run the previous Claude flagship)",
    )
    ap.add_argument("--split", default="test")
    ap.add_argument(
        "--prompt-style",
        choices=("direct", "cot"),
        default="direct",
        help="direct=one-line reasoning + answer; "
             "cot=Cao&Young-style describe->uncanny->per-caption-judge->answer",
    )
    ap.add_argument("--shots", type=int, default=0, help="0 = zero-shot; N = few-shot from train")
    ap.add_argument(
        "--gpt-effort",
        choices=("minimal", "low", "medium", "high"),
        default="low",
        help="GPT-5 reasoning effort (Responses API). Default 'low' reproduces the "
             "original headline run; use 'high' to match Gemini's HIGH thinking budget.",
    )
    ap.add_argument("--limit", type=int, default=None, help="cap #items (smoke test)")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between calls")
    ap.add_argument(
        "--sanity",
        choices=("none", "blank", "shuffle"),
        default="none",
        help="none=real images; blank=gray square; shuffle=prev item's image",
    )
    args = ap.parse_args()

    model_string = args.model or MODEL_STRINGS[args.provider]
    model_tag = re.sub(r"[^A-Za-z0-9]+", "-", model_string)
    shot_tag = f"{args.shots}shot"
    sanity_suffix = "" if args.sanity == "none" else f"_{args.sanity}"
    style_suffix = "" if args.prompt_style == "direct" else f"_{args.prompt_style}"
    # tag the effort only for gpt + non-default, so the high-effort run is saved
    # separately from the original 'low' headline file.
    effort_suffix = (f"_eff-{args.gpt_effort}"
                     if args.provider == "gpt" and args.gpt_effort != "low" else "")
    out_path = f"results_{args.provider}_{model_tag}_{shot_tag}{style_suffix}{sanity_suffix}{effort_suffix}.jsonl"

    prompt_template = PROMPT_TEMPLATES[args.prompt_style]

    print(f"Provider: {args.provider}  |  Model: {model_string}  |  {shot_tag}  |  prompt: {args.prompt_style}")
    if args.sanity != "none":
        print(f"Sanity: {args.sanity}")
    print(f"Loading Hessel matching split: {args.split} ...")
    ds = load_dataset("jmhessel/newyorker_caption_contest", "matching")[args.split]
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"Items: {len(ds)}")

    blank_b64 = blank_cartoon_b64() if args.sanity == "blank" else None
    shuffled_images_b64 = None
    if args.sanity == "shuffle" and len(ds) > 0:
        shuffled_images_b64 = [image_to_b64_png(ex["image"]) for ex in ds]

    fewshot = build_fewshot(args.shots)
    if fewshot:
        print(f"Few-shot examples loaded from train: {len(fewshot)}")
    backend_kwargs = {"fewshot": fewshot, "prompt_template": prompt_template}
    if args.prompt_style == "cot":
        # CoT emits visible per-caption analysis; give every provider headroom so
        # the closing <answer> is never truncated (Claude's direct default is 4096).
        backend_kwargs["max_tokens"] = 8192
    if args.provider == "gpt":
        backend_kwargs["reasoning_effort"] = args.gpt_effort
        print(f"GPT reasoning effort: {args.gpt_effort}")
    backend = BACKENDS[args.provider](model_string, **backend_kwargs)

    n = 0
    correct = 0
    skipped = 0
    with open(out_path, "w") as fout:
        for idx, ex in enumerate(tqdm(ds, desc=args.provider)):
            captions = ex["caption_choices"]            # list of 5 strings
            gold_letter = ex["label"]                    # "A".."E"
            if args.sanity == "blank":
                img_b64 = blank_b64
            elif args.sanity == "shuffle":
                img_b64 = shuffled_images_b64[(idx - 1) % len(shuffled_images_b64)]
            else:
                img_b64 = image_to_b64_png(ex["image"])

            raw = backend.call(img_b64, captions)
            pred = parse_letter(raw)

            if pred is None:
                skipped += 1
                row = {"label": gold_letter, "pred": None, "correct": False,
                       "parse_failed": True, "raw": (raw or "")[:500]}
            else:
                is_corr = (pred == gold_letter)
                correct += int(is_corr)
                row = {"label": gold_letter, "pred": pred, "correct": is_corr,
                       "raw": (raw or "")[:500]}
            n += 1
            fout.write(json.dumps(row) + "\n")
            fout.flush()
            if args.sleep:
                time.sleep(args.sleep)

    acc = correct / n if n else 0.0
    lo, hi = wilson_ci(correct, n)
    print("\n" + "=" * 56)
    print(f"  Provider:        {args.provider}  ({model_string})")
    print(f"  Condition:       {shot_tag}  |  prompt: {args.prompt_style}")
    print(f"  Sanity mode:     {args.sanity}")
    print(f"  Items scored:    {n}   (parse failures: {skipped})")
    print(f"  Correct:         {correct}")
    print(f"  Accuracy:        {acc*100:.2f}%")
    print(f"  95% Wilson CI:   [{lo*100:.2f}%, {hi*100:.2f}%]")
    print(f"  Results saved:   {out_path}")
    print("=" * 56)


if __name__ == "__main__":
    main()
