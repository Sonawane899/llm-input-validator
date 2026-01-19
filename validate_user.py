
import json
import os
import sys
import time
from typing import Dict, Any
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = "You are a strict validation engine. You only return JSON."

HIGH_LEVEL_PROMPT = '''
Validate this user profile using real-world standards.
Rules:
- Do not invent or infer missing values
- Ignore fields that are missing or null
- Ground all messages strictly in input values
- Do not add extra fields
- Report all applicable issues
- Use real-world standards (email validity, E.164 phone, ISO-2 country codes)

Return ONLY valid JSON in this schema:
{
  "is_valid": boolean,
  "errors": string[],
  "warnings": string[]
}
'''

def build_prompt(user_data: Dict[str, Any]) -> str:
    return f"""User profile input:
{json.dumps(user_data, indent=2)}

{HIGH_LEVEL_PROMPT}"""

def call_llm(prompt: str, retries: int = 2) -> Dict[str, Any]:
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0
            )
            content = response.choices[0].message.content.strip()
            result = json.loads(content)

            if not all(k in result for k in ("is_valid", "errors", "warnings")):
                raise ValueError("Invalid schema")

            return result

        except Exception as e:
            if attempt == retries:
                raise RuntimeError(f"LLM validation failed: {e}")
            time.sleep(1)

    raise RuntimeError("Unreachable")

def main():
    if len(sys.argv) != 2:
        print("Usage: python validate_user.py user.json")
        sys.exit(1)

    input_path = sys.argv[1]

    if not os.path.exists(input_path):
        print(f"File not found: {input_path}")
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as f:
        user_data = json.load(f)

    prompt = build_prompt(user_data)
    result = call_llm(prompt)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
