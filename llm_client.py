from __future__ import annotations

from openai import OpenAI


class KimiClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.moonshot.cn/v1",
        model: str = "kimi-k2-0905-preview",
    ) -> None:
        if not api_key:
            raise ValueError("MOONSHOT_API_KEY is required")
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        as_json: bool = False,
    ) -> str:
        kwargs = {}
        if as_json:
            kwargs["response_format"] = {"type": "json_object"}

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=2048,
            **kwargs,
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("Empty response from model")
        return content.strip()
