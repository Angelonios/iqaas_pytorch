
from collections import OrderedDict
import gc

import pyiqa
from pyiqa.models.inference_model import InferenceModel
import torch
from torch import Tensor, cuda, device

from lib.model import (
    ConfigList,
    Error,
    MeasurementArguments,
    MeasurementResult,
    ModelConfig,
    ModelList,
    Version,
)
from lib.wrapper_checks import images_have_same_sizes, is_folder, need_same_sized_images


def list_models() -> list[str]:
    return pyiqa.list_models()


def default_configs() -> OrderedDict:
    return pyiqa.default_model_configs.DEFAULT_CONFIGS


def get_kwargs(args: MeasurementArguments, type: str) -> dict:
    kwargs = getattr(args, type).kwargs
    return kwargs if kwargs else {}


def get_metric_kwargs(args: MeasurementArguments) -> dict:
    return get_kwargs(args, "metric")


def get_inference_kwargs(args: MeasurementArguments) -> dict:
    return get_kwargs(args, "inference")


def get_metric(args: MeasurementArguments) -> InferenceModel:
    d = device("cuda") if cuda.is_available() else device("cpu")
    kwargs = get_metric_kwargs(args)
    metric = pyiqa.create_metric(args.metric.name, device=d, **kwargs)
    return metric


def prepare_response(args: MeasurementArguments, metric: InferenceModel, result: dict | Tensor, result_value: dict | float) -> MeasurementResult:
    clear_memory(metric, result)
    return MeasurementResult(
        metric_name=args.metric.name,
        metric_value=result_value,
        lower_better=metric.lower_better,
        score_range=metric.score_range,
    )


def clear_memory(metric, result):
    del metric
    del result
    gc.collect()
    with torch.no_grad():
        torch.cuda.empty_cache()


def get_metric_config(model_name: str) -> dict:
    # make sure you check if the model_name is valid before using this function
    config_list = default_configs()
    model_config = config_list.get(model_name) or {}
    return model_config


def get_version() -> Version:
    parsed_version = ".".join([str(i) for i in pyiqa.version.version_info])
    return Version(data=parsed_version)


def get_model_list() -> ModelList:
    model_list = list_models()
    return ModelList(data=model_list)


def get_default_model_configs() -> ConfigList:
    config_list = default_configs()
    return ConfigList(data=config_list)


def get_default_model_config(metric_name: str) -> ModelConfig:
    config_list = default_configs()
    metric_config = config_list.get(metric_name)
    return ModelConfig(data=metric_config)


def unsupported_metric(metric_name: str) -> Error:
    return Error(error_msg=f"Metric '{metric_name}' not supported by IQA-Pytorch project!")


def untested_metric(metric_name: str) -> Error:
    return Error(error_msg=f"Metric '{metric_name}' not supported by containerized IQA-Pytorch project!")


def measure_inception_score(args: MeasurementArguments) -> Error | MeasurementResult:
    if not is_folder(args.inference.input):
        return Error(error_msg=f"Metric '{args.metric.name}' requires input to be a folder!")
    else:
        return inception_score(args)


def inception_score(args: MeasurementArguments) -> MeasurementResult:
    metric = get_metric(args)
    kwargs = get_inference_kwargs(args)
    result = metric(args.inference.input, **kwargs)
    return prepare_response(args, metric, result, result)


def measure_reference_distribution(args: MeasurementArguments) -> Error | MeasurementResult:
    if not is_folder(args.inference.input):
        return Error(error_msg=f"Metric '{args.metric.name}' requires input to be a folder!")
    if args.inference.reference:
        if not is_folder(args.inference.reference):
            return Error(error_msg=f"Metric '{args.metric.name}' requires reference to be a folder!")
    else:
        kwargs = get_inference_kwargs(args)
        if "dataset_name" not in kwargs:
            return Error(error_msg=f"No reference dataset provided for '{args.metric.name}'! Please choose a dataset_name or a folder.")
    return fid_score(args)


def fid_score(args: MeasurementArguments) -> MeasurementResult:
    metric = get_metric(args)
    kwargs = get_inference_kwargs(args)
    result = metric(args.inference.input, args.inference.reference, **kwargs)
    return prepare_response(args, metric, result, result)


def measure_clip_score(args: MeasurementArguments) -> Error | MeasurementResult:
    if is_folder(args.inference.input):
        return Error(error_msg=f"Metric '{args.metric.name}' requires input to be a file!")
    if not args.inference.caption_list:
        return Error(error_msg=f"Metric '{args.metric.name}' requires a non empty caption_list!")
    return clip_score(args)


def clip_score(args: MeasurementArguments) -> MeasurementResult:
    metric = get_metric(args)
    kwargs = get_inference_kwargs(args)
    caption_list = args.inference.caption_list
    results = metric(args.inference.input, caption_list=caption_list, **kwargs)
    clip_scores = results.cpu().numpy()
    result = {"caption_scores": {}}
    for idx, caption in enumerate(args.inference.caption_list):
        result["caption_scores"][caption] = clip_scores[idx].item()
    result["min"] = clip_scores.min().item()
    result["max"] = clip_scores.max().item()
    return prepare_response(args, metric, result, result)


def nr_metric_mode_score(args: MeasurementArguments) -> Error | MeasurementResult:
    if is_folder(args.inference.input):
        return Error(error_msg=f"Metric '{args.metric.name}' requires input to be a file!")
    metric = get_metric(args)
    kwargs = get_inference_kwargs(args)
    result = metric(args.inference.input, **kwargs)
    return prepare_response(args, metric, result, result.item())


def fr_metric_mode_score(args: MeasurementArguments) -> Error | MeasurementResult:
    if not args.inference.reference:
        return Error(error_msg=f"Metric '{args.metric.name}' requires a reference!")
    if is_folder(args.inference.input) or is_folder(args.inference.reference):
        return Error(error_msg=f"Metric '{args.metric.name}' requires both input and reference to be files!")
    if need_same_sized_images(args.metric.name):
        if not images_have_same_sizes(args.inference.input, args.inference.reference):
            return Error(error_msg=f"Metric '{args.metric.name}' requires both input and reference images to have the same shape!")
    metric = get_metric(args)
    kwargs = get_inference_kwargs(args)
    result = metric(args.inference.input, args.inference.reference, **kwargs)
    return prepare_response(args, metric, result, result.item())
