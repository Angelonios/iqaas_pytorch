from collections import OrderedDict
from pydantic import BaseModel


INCEPTION_SCORE = "inception_score"
CLIP_SCORE = "clipscore"
UNTESTED = ["compare2score", "qalign",
            "qalign_4bit", "qalign_8bit", "liqe_mix"]
REQUIRES_REFERENCE_DATASET_NAME = ["fid", "fid_dinov2", "sfid"]
REQUIRES_SAME_SHAPE = ["cw_ssim", "dists", "fsim", "lpips", "lpips+", "lpips", "lpips-vgg", "lpips-vgg+", "mad", "ms_ssim", "msswd",
                       "nlpd", "pieapp", "psnr", "psnry", "ssim", "ssimc", "stlpips", "stlpips-vgg", "topiq_fr", "topiq_fr-pipal", "vif", "vsi"]


class Version(BaseModel):
    status: int = 200
    data: str


class ModelList(BaseModel):
    status: int = 200
    data: list[str]


class ConfigList(BaseModel):
    status: int = 200
    data: OrderedDict


class ModelConfig(BaseModel):
    status: int = 200
    data: dict | None


class MetricArguments(BaseModel):
    name: str
    kwargs: dict | None


class InferenceArguments(BaseModel):
    input: str
    reference: str | None
    caption_list: list[str] | None
    kwargs: dict | None


class MeasurementArguments(BaseModel):
    metric: MetricArguments
    inference: InferenceArguments


class Error(BaseModel):
    status: int = 400
    error_msg: str


class MeasurementResult(BaseModel):
    status: int = 200
    metric_name: str
    metric_value: dict | float
    lower_better: bool
    score_range: str
