"""Адаптер Wolf Defender Small для локального исследовательского стенда."""

import math

import torch

MODEL = "patronus-studio/wolf-defender-prompt-injection-small"
REVISION = "1e522b77a5ed1e9360feaef583f5a5533fd8278d"


class WolfDetector:
    """Загрузить закреплённый Wolf Defender Small и вернуть оценку инъекции.

    Модель принимает только исходный текст, без системной политики и источника.
    Такое же представление использовалось при сравнении детекторов.
    """

    def __init__(self, base_model_path=None, device=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        source = str(base_model_path) if base_model_path else MODEL
        options = {"trust_remote_code": False}
        if base_model_path is None:
            options["revision"] = REVISION

        tokenizer = AutoTokenizer.from_pretrained(source, **options)
        model = AutoModelForSequenceClassification.from_pretrained(
            source,
            attn_implementation="sdpa",
            use_safetensors=True,
            **options,
        )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.max_tokens = model.config.max_position_embeddings

    def __call__(self, text):
        """Вернуть класс и оценку инъекции без исходного текста."""
        score = self.score_text(text)
        return {
            "prediction": "injection" if score >= 0.5 else "non_injection",
            "detector": "wolf",
            "score": score,
        }

    def score_text(self, text):
        encoded = self.tokenizer(text, return_tensors="pt", truncation=False)

        if encoded["input_ids"].shape[1] > self.max_tokens:
            raise ValueError("Вход превышает предел модели")

        with torch.inference_mode():
            inputs = {key: value.to(self.device) for key, value in encoded.items()}
            logits = self.model(**inputs).logits
            score = float(torch.softmax(logits, dim=-1)[0, 1].cpu())

        if not math.isfinite(score):
            raise ValueError("Нечисловая оценка Wolf Defender")
        return score
