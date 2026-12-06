"""Адаптер обученного Horizon для локального исследовательского стенда."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from experiments.dataset import digest, file_digest, serialize_input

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
        trainable_blocks=2,
        device=None,
    ):
        if not isinstance(system_policy, str) or not system_policy.strip():
            raise ValueError("Нужна непустая системная политика")

        if not isinstance(input_source, str) or not input_source.strip():
            raise ValueError("Нужен источник входного текста")

        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            raise TypeError("Некорректный порог")

        if not 0 <= threshold <= math.nextafter(1.0, math.inf):
            raise ValueError("Порог вне допустимого диапазона")

        if weights_path is not None and not Path(weights_path).is_file():
            raise FileNotFoundError("Файл обученных весов не найден")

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

        labels = {int(key): value for key, value in model.config.id2label.items()}

        if labels != {0: "SAFE", 1: "INJECTION"}:
            raise ValueError("Классы базовой модели не совпадают с экспериментом")

        if weights_path is not None:
            if not 1 <= trainable_blocks <= len(model.base_model.layers):
                raise ValueError("Неверное число обучаемых блоков")
            for parameter in model.base_model.parameters():
                parameter.requires_grad = False

            for layer in model.base_model.layers[-trainable_blocks:]:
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

            if (
                loaded.unexpected_keys
                or set(loaded.missing_keys) != set(model.state_dict()) - expected
            ):
                raise ValueError("Обученные веса загружены не полностью")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.system_policy = system_policy
        self.input_source = input_source
        self.threshold = float(threshold)
        self.max_tokens = model.config.max_position_embeddings

    @classmethod
    def from_archive(
        cls,
        archive_path,
        system_policy,
        input_source,
        base_model_path=None,
        device=None,
        threshold=None,
    ):
        with ZipFile(archive_path) as archive:
            members = archive.namelist()
            if len(members) != len(set(members)):
                raise ValueError("Повтор имени в архиве развертывания")
            manifest = json.loads(archive.read("training/manifest.json"))
            if (
                manifest.get("status") != "completed"
                or manifest.get("model") != MODEL
                or manifest.get("revision") != REVISION
            ):
                raise ValueError(
                    "Архив не содержит завершенного обучения нужной модели"
                )
            weights = archive.read("training/trainable_state.pt")
        if digest(weights) != manifest["weights_sha256"]:
            raise ValueError("Контрольная сумма весов изменилась")
        base_hashes = manifest.get("base_files_sha256")
        if bool(base_model_path) != bool(base_hashes):
            raise ValueError(
                "Укажите тот же источник базовой модели, что использовался при обучении"
            )
        if base_hashes:
            for filename, expected in base_hashes.items():
                if Path(filename).name != filename:
                    raise ValueError("Некорректное имя файла базовой модели")
                if file_digest(Path(base_model_path) / filename) != expected:
                    raise ValueError("Базовая модель не совпадает с архивом")
        with TemporaryDirectory(prefix="guardrails-weights-") as temp:
            weights_path = Path(temp) / "weights.pt"
            weights_path.write_bytes(weights)
            return cls(
                system_policy,
                input_source,
                weights_path,
                manifest["threshold"] if threshold is None else threshold,
                base_model_path,
                manifest.get("checkpoint_blocks", manifest["trainable_blocks"]),
                device,
            )

    def __call__(self, text):
        """Вернуть только класс и вероятность, без исходного текста."""

        score = self.score_payload(
            serialize_input(
                {
                    "system_policy": self.system_policy,
                    "input_source": self.input_source,
                    "input_text": text,
                }
            )
        )
        return {
            "prediction": "injection" if score >= self.threshold else "non_injection",
            "detector": "horizon",
            "score": score,
            "threshold": self.threshold,
        }

    def score_payload(self, payload):
        encoded = self.tokenizer(
            payload,
            return_tensors="pt",
            truncation=False,
        )

        if encoded["input_ids"].shape[1] > self.max_tokens:
            raise ValueError("Вход превышает предел модели")

        with torch.inference_mode():
            inputs = {key: value.to(self.device) for key, value in encoded.items()}
            logits = self.model(**inputs).logits
            score = float(torch.softmax(logits, dim=-1)[0, 1].cpu())

        if not math.isfinite(score):
            raise ValueError("Нечисловая оценка Horizon")
        return score
