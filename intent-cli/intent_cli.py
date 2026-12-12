import argparse
import asyncio
import json
from typing import Literal

from pydantic import BaseModel, ValidationError

PROMPT = (
    "Clinic ke message ka maqsad batao. Sirf JSON jawab do, in mein se ek: "
    '{"intent": "book"} ya {"intent": "cancel"} ya {"intent": "other"}. '
    "Koi aur lafz mat likho."
)


class Intent(BaseModel):
    intent: Literal["book", "cancel", "other"]


async def fake_llm(text):
    lower = text.lower()
    if "cancel" in lower:
        label = "cancel"
    elif "appointment" in lower:
        label = "book"
    else:
        label = "other"
    return json.dumps({"intent": label})


async def gemini_llm(text):
    import os

    from dotenv import load_dotenv
    from google import genai
    from google.genai import types

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY set nahi hai. intent-cli/.env mein nayi Gemini API key add karo."
        )
    if len(api_key) < 30:
        raise RuntimeError(
            "GEMINI_API_KEY incomplete ya invalid hai. Google AI Studio se poori nayi API key copy karo."
        )

    client = genai.Client(api_key=api_key)
    try:
        response = await client.aio.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            contents=text,
            config=types.GenerateContentConfig(system_instruction=PROMPT),
        )
    except Exception as exc:
        status_code = getattr(exc, "status_code", None)
        if status_code in (400, 401, 403):
            raise RuntimeError(
                "Gemini API key invalid ya unauthorized hai. Key revoke/recreate karke .env update karo."
            ) from exc
        if status_code == 404:
            raise RuntimeError(
                "Configured GEMINI_MODEL available nahi hai. GEMINI_MODEL value verify karo."
            ) from exc
        raise RuntimeError("Gemini API request fail hui. Internet aur API access verify karo.") from exc
    return response.text


def strip_fences(raw):
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
    return raw.strip()


async def classify(text, llm, max_tries=3):
    for attempt in range(1, max_tries + 1):
        raw = await llm(text)
        try:
            intent = Intent.model_validate_json(strip_fences(raw)).intent
            return {"message": text, "intent": intent, "ok": True, "tries": attempt}
        except ValidationError:
            pass
    return {"message": text, "intent": "other", "ok": False, "tries": max_tries}


async def run_all(messages, llm, max_tries=3):
    results = await asyncio.gather(*(classify(m, llm, max_tries) for m in messages))
    fallback_count = len([r for r in results if not r["ok"]])
    return {"results": results, "fallback_count": fallback_count}


def main():
    parser = argparse.ArgumentParser(description="Clinic messages ka intent nikalo")
    parser.add_argument("file", help="text file, har line ek message")
    parser.add_argument("--llm", choices=["fake", "gemini"], default="fake")
    args = parser.parse_args()

    with open(args.file, encoding="utf-8") as f:
        messages = [line.strip() for line in f if line.strip()]

    llm = fake_llm if args.llm == "fake" else gemini_llm
    output = asyncio.run(run_all(messages, llm))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()