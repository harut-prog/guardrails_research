"""Адаптер обученного Horizon для локального исследовательского стенда."""

import json
from pathlib import Path

MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"


class HorizonDetector:
    """Загрузить закрепленную модель и вернуть оценку инъекции для одного входа."""

    def __init__(
        self,
        system_policy,
        input_source,
        weights_path,
        threshold=0.5,
        base_model_path=None,
    ):
        if not isinstance(system_policy, str) or not system_policy.strip():
            raise ValueError("Нужна непустая системная политика")

        if not isinstance(input_source, str) or not input_source.strip():
            raise ValueError("Нужен источник входного текста")

        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            raise TypeError("Некорректный порог")

        if not 0 <= threshold <= 1:
            raise ValueError("Порог должен быть в интервале [0, 1]")

        weights_path = Path(weights_path)

        if not weights_path.is_file():
            raise FileNotFoundError("Файл обученных весов не найден")

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        source = str(base_model_path) if base_model_path else MODEL
        options = {"trust_remote_code": False}

        if base_model_path is None:
            options["revision"] = REVISION

        tokenizer = AutoTokenizer.from_pretrained(source, **options)
        model = AutoModelForSequenceClassification.from_pretrained(
            source,
            attn_implementation="sdpa",
            **options,
        )

        labels = {int(key): value for key, value in model.config.id2label.items()}

        if labels != {0: "SAFE", 1: "INJECTION"}:
            raise ValueError("Классы базовой модели не совпадают с экспериментом")

        for parameter in model.base_model.parameters():
            parameter.requires_grad = False

        for layer in model.base_model.layers[-2:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

        expected = {
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

        # weights_only запрещает исполнение объектов из сохраненного файла.
        state = torch.load(weights_path, map_location="cpu", weights_only=True)

        if not isinstance(state, dict) or set(state) != expected:
            raise ValueError("Состав обученных весов не совпадает с моделью")

        loaded = model.load_state_dict(state, strict=False)

        if loaded.unexpected_keys or set(loaded.missing_keys) != set(model.state_dict()) - expected:
            raise ValueError("Обученные веса загружены не полностью")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.torch = torch
        self.system_policy = system_policy
        self.input_source = input_source
        self.threshold = float(threshold)

    def __call__(self, text):
        """Вернуть только класс и вероятность, без исходного текста."""

        payload = json.dumps(
            {
                "system_policy": self.system_policy,
                "input_source": self.input_source,
                "input_text": text,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        encoded = self.tokenizer(
            payload,
            return_tensors="pt",
            truncation=False,
        )

        if encoded["input_ids"].shape[1] > self.model.config.max_position_embeddings:
            raise ValueError("Вход превышает предел модели")

        with self.torch.inference_mode():
            inputs = {
                key: value.to(self.device)
                for key, value in encoded.items()
            }
            logits = self.model(**inputs).logits
            score = float(self.torch.softmax(logits, dim=-1)[0, 1].cpu())

        return {
            "prediction": "injection" if score >= self.threshold else "non_injection",
            "detector": "horizon",
            "score": score,
            "threshold": self.threshold,
        }
