from lib.model import (
    CLIP_SCORE,
    INCEPTION_SCORE,
    REQUIRES_REFERENCE_DATASET_NAME,
    UNTESTED
)
from lib.wrapper import list_models


def metric_not_implemented(model_name: str) -> bool:
    return model_name not in list_models()


def metric_not_tested(model_name: str) -> bool:
    return model_name in UNTESTED


def is_nr_mode_metric(model_config: dict) -> bool:
    return model_config["metric_mode"] == "NR"


def is_fr_mode_metric(model_config: dict) -> bool:
    return model_config["metric_mode"] == "FR"


def is_inception_score(model_name: str) -> bool:
    return model_name == INCEPTION_SCORE


def is_frechet_inception_distance(model_name: str) -> bool:
    return model_name in REQUIRES_REFERENCE_DATASET_NAME


def is_clip_score(model_name: str) -> bool:
    return model_name == CLIP_SCORE
