from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from lib.api_checks import (
    is_clip_score,
    is_fr_mode_metric,
    is_frechet_inception_distance,
    is_inception_score,
    is_nr_mode_metric,
    metric_not_implemented,
    metric_not_tested,
)
from lib.model import (
    ConfigList,
    Error,
    MeasurementArguments,
    MeasurementResult,
    ModelConfig,
    ModelList,
    Version,
)
from lib.wrapper import (
    fr_metric_mode_score,
    get_default_model_config,
    get_default_model_configs,
    get_metric_config,
    get_model_list,
    get_version,
    measure_clip_score,
    measure_inception_score,
    measure_reference_distribution,
    nr_metric_mode_score,
    unsupported_metric,
    untested_metric,
)

app = FastAPI()


@app.get("/version")
def version() -> Version:
    return get_version()


@app.get("/list_models")
def list_models() -> ModelList:
    return get_model_list()


@app.get("/default_model_configs")
def default_model_configs() -> ConfigList:
    return get_default_model_configs()


@app.get("/default_model_config/{metric_name}")
def default_model_config(metric_name: str) -> ModelConfig:
    return get_default_model_config(metric_name)


@app.exception_handler(RequestValidationError)
def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    err = Error(status=422, error_msg="Wrong request!").model_dump()
    return JSONResponse(status_code=422, content=err)


@app.post("/measure")
def measure(args: MeasurementArguments) -> Error | MeasurementResult:
    if metric_not_implemented(args.metric.name):
        return unsupported_metric(args.metric.name)
    if metric_not_tested(args.metric.name):
        return untested_metric(args.metric.name)
    if is_inception_score(args.metric.name):
        return measure_inception_score(args)
    if is_frechet_inception_distance(args.metric.name):
        return measure_reference_distribution(args)

    if is_clip_score(args.metric.name):
        return measure_clip_score(args)

    metric_config = get_metric_config(args.metric.name)
    if is_nr_mode_metric(metric_config):
        return nr_metric_mode_score(args)
    if is_fr_mode_metric(metric_config):
        return fr_metric_mode_score(args)
    return Error(error_msg=f"Wrong request!\n{args}")
