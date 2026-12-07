"""최근 30일 소비량 시퀀스로 다음 날 소비량을 예측하는 GRU 모델."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from feedbridge_ai.data_source import load_consumption_dataset
from feedbridge_ai.settings import Settings, get_settings

SEQUENCE_LENGTH = 30
HIDDEN_SIZE = 64
NUM_LAYERS = 2
BATCH_SIZE = 512
EPOCHS = 15
LEARNING_RATE = 0.001

MODEL_FILE_NAME = "gru_consumption.pt"
METADATA_FILE_NAME = "gru_consumption_metadata.json"


class GRUConsumptionModel(nn.Module):
    """소비량 시퀀스를 입력받아 다음 날 소비량을 예측하는 GRU."""

    def __init__(
            self,
            hidden_size: int = HIDDEN_SIZE,
            num_layers: int = NUM_LAYERS,
    ) -> None:
        super().__init__()

        self.gru = nn.GRU(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )

        self.output_layer = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """최근 30일 소비량 시퀀스를 다음 날 예측값으로 변환한다."""
        _, hidden = self.gru(sequence)
        return self.output_layer(hidden[-1]).squeeze(1)


def _get_device() -> torch.device:
    """CUDA 사용 가능 시 GPU, 아니면 CPU를 선택한다."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_model_path(settings: Settings) -> Path:
    """GRU 모델 저장 경로를 반환한다."""
    settings.model_artifacts_dir.mkdir(parents=True, exist_ok=True)
    return settings.model_artifacts_dir / MODEL_FILE_NAME


def _get_metadata_path(settings: Settings) -> Path:
    """GRU 학습 메타데이터 저장 경로를 반환한다."""
    settings.model_artifacts_dir.mkdir(parents=True, exist_ok=True)
    return settings.model_artifacts_dir / METADATA_FILE_NAME


def _build_sequences(
        settings: Settings,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """농가·상품별 소비 이력에서 30일 입력 시퀀스와 정답을 만든다."""
    history = load_consumption_dataset(settings)
    history = history.sort_values(
        ["farm_id", "product_id", "usage_date"],
    ).reset_index(drop=True)

    sequences: list[np.ndarray] = []
    targets: list[float] = []
    metadata_rows: list[dict[str, object]] = []

    for (farm_id, product_id), group in history.groupby(
            ["farm_id", "product_id"],
            observed=True,
    ):
        group = group.sort_values("usage_date").reset_index(drop=True)
        values = group["consumed_kg"].astype(float).to_numpy()

        if len(values) <= SEQUENCE_LENGTH:
            continue

        log_values = np.log1p(values)

        for index in range(SEQUENCE_LENGTH, len(group)):
            sequences.append(log_values[index - SEQUENCE_LENGTH:index])
            targets.append(log_values[index])

            row = group.iloc[index]

            metadata_rows.append(
                {
                    "farm_id": farm_id,
                    "farm_name": row["farm_name"],
                    "product_id": product_id,
                    "product_name": row["product_name"],
                    "livestock_type": row["livestock_type"],
                    "feeding_stage": row["feeding_stage"],
                    "usage_date": row["usage_date"],
                }
            )

    if not sequences:
        raise ValueError("GRU 학습에 필요한 30일 이상 소비 이력이 없습니다.")

    sequence_array = np.asarray(
        sequences,
        dtype=np.float32,
    ).reshape(-1, SEQUENCE_LENGTH, 1)

    target_array = np.asarray(targets, dtype=np.float32)

    return sequence_array, target_array, pd.DataFrame(metadata_rows)


def _split_by_time(
        sequences: np.ndarray,
        targets: np.ndarray,
        metadata: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """예측 대상 날짜 기준으로 학습·검증 데이터를 시간 순서로 분리한다."""
    dates = sorted(metadata["usage_date"].dt.normalize().unique())

    if len(dates) < 2:
        raise ValueError("GRU 학습·검증 분할을 위한 날짜가 부족합니다.")

    split_index = max(1, int(len(dates) * 0.8))
    split_index = min(split_index, len(dates) - 1)
    validation_start_date = dates[split_index]

    train_mask = metadata["usage_date"] < validation_start_date
    validation_mask = ~train_mask

    if not train_mask.any() or not validation_mask.any():
        raise ValueError("GRU 학습·검증 데이터 분할에 실패했습니다.")

    return (
        sequences[train_mask.to_numpy()],
        targets[train_mask.to_numpy()],
        sequences[validation_mask.to_numpy()],
        targets[validation_mask.to_numpy()],
        metadata.loc[validation_mask].reset_index(drop=True),
    )


def train_gru_consumption_model(
        settings: Settings | None = None,
) -> dict[str, float | int | str]:
    """GRU 모델을 학습하고 가장 성능이 좋은 모델을 저장한다."""
    settings = settings or get_settings()

    torch.manual_seed(42)
    np.random.seed(42)

    sequences, targets, metadata = _build_sequences(settings)

    (
        train_sequences,
        train_targets,
        validation_sequences,
        validation_targets,
        validation_metadata,
    ) = _split_by_time(sequences, targets, metadata)

    device = _get_device()

    train_dataset = TensorDataset(
        torch.from_numpy(train_sequences),
        torch.from_numpy(train_targets),
    )

    validation_dataset = TensorDataset(
        torch.from_numpy(validation_sequences),
        torch.from_numpy(validation_targets),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = GRUConsumptionModel().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    model_path = _get_model_path(settings)
    best_validation_loss = float("inf")

    for _ in range(EPOCHS):
        model.train()

        for sequence_batch, target_batch in train_loader:
            sequence_batch = sequence_batch.to(device)
            target_batch = target_batch.to(device)

            optimizer.zero_grad()

            prediction = model(sequence_batch)
            loss = criterion(prediction, target_batch)

            loss.backward()
            optimizer.step()

        model.eval()
        validation_loss_sum = 0.0

        with torch.no_grad():
            for sequence_batch, target_batch in validation_loader:
                sequence_batch = sequence_batch.to(device)
                target_batch = target_batch.to(device)

                prediction = model(sequence_batch)
                validation_loss_sum += criterion(
                    prediction,
                    target_batch,
                ).item() * len(target_batch)

        validation_loss = validation_loss_sum / len(validation_dataset)

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "hidden_size": HIDDEN_SIZE,
                    "num_layers": NUM_LAYERS,
                    "sequence_length": SEQUENCE_LENGTH,
                },
                model_path,
            )

    best_model = load_gru_consumption_model(settings)
    best_model.eval()

    with torch.no_grad():
        validation_tensor = torch.from_numpy(validation_sequences).to(device)

        predicted_log_values = (
            best_model(validation_tensor)
            .cpu()
            .numpy()
        )

    predicted_values = np.expm1(predicted_log_values).clip(min=0)
    actual_values = np.expm1(validation_targets)

    mae = mean_absolute_error(actual_values, predicted_values)
    rmse = root_mean_squared_error(actual_values, predicted_values)

    result = {
        "model_type": "GRU",
        "device": str(device),
        "sequence_length": SEQUENCE_LENGTH,
        "train_sequences": len(train_sequences),
        "validation_sequences": len(validation_sequences),
        "validation_start_date": str(
            validation_metadata["usage_date"].min().date()
        ),
        "validation_end_date": str(
            validation_metadata["usage_date"].max().date()
        ),
        "validation_loss": round(float(best_validation_loss), 6),
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
    }

    _get_metadata_path(settings).write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def load_gru_consumption_model(
        settings: Settings | None = None,
) -> GRUConsumptionModel:
    """저장된 GRU 모델을 불러온다."""
    settings = settings or get_settings()
    device = _get_device()
    model_path = _get_model_path(settings)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"학습 모델이 없습니다: {model_path}\n"
            "먼저 train_gru_consumption_model()을 실행하세요."
        )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    model = GRUConsumptionModel(
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    return model


def predict_next_day_gru(
        settings: Settings | None = None,
) -> pd.DataFrame:
    """각 농가·상품의 최근 30일 소비량으로 다음 날 소비량을 예측한다."""
    settings = settings or get_settings()
    device = _get_device()

    history = load_consumption_dataset(settings)
    history = history.sort_values(
        ["farm_id", "product_id", "usage_date"],
    ).reset_index(drop=True)

    sequences: list[np.ndarray] = []
    metadata_rows: list[dict[str, object]] = []

    for (farm_id, product_id), group in history.groupby(
            ["farm_id", "product_id"],
            observed=True,
    ):
        group = group.sort_values("usage_date").reset_index(drop=True)

        if len(group) < SEQUENCE_LENGTH:
            continue

        recent_values = group["consumed_kg"].astype(float).tail(
            SEQUENCE_LENGTH,
        )

        last_row = group.iloc[-1]
        prediction_date = last_row["usage_date"] + pd.Timedelta(days=1)

        sequences.append(np.log1p(recent_values.to_numpy(dtype=np.float32)))

        metadata_rows.append(
            {
                "farm_id": farm_id,
                "farm_name": last_row["farm_name"],
                "product_id": product_id,
                "product_name": last_row["product_name"],
                "livestock_type": last_row["livestock_type"],
                "feeding_stage": last_row["feeding_stage"],
                "usage_date": prediction_date,
            }
        )

    if not sequences:
        raise ValueError("다음 날 예측에 필요한 30일 소비 이력이 없습니다.")

    input_tensor = torch.from_numpy(
        np.asarray(sequences, dtype=np.float32).reshape(
            -1,
            SEQUENCE_LENGTH,
            1,
        )
    ).to(device)

    model = load_gru_consumption_model(settings)
    model.eval()

    with torch.no_grad():
        predicted_log_values = model(input_tensor).cpu().numpy()

    result = pd.DataFrame(metadata_rows)
    result["predicted_consumed_kg"] = np.expm1(
        predicted_log_values,
    ).clip(min=0)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result.sort_values(
        ["usage_date", "farm_id", "product_id"],
    ).reset_index(drop=True)


if __name__ == "__main__":
    result = train_gru_consumption_model()
    print(json.dumps(result, ensure_ascii=False, indent=2))