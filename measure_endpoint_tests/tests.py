import json

import requests
from measure_endpoint_tests.test_data import (
    CLIPSCORE,
    FID_MODEL,
    FR_MODEL,
    FR_MODEL_SAME_SIZE,
    INCEPTION_SCORE,
    INPUT_FOLDER,
    INPUT_IMAGE,
    INPUT_IMAGE_SAME_SIZE,
    NR_MODEL,
    PORT,
    REFERENCE_FOLDER,
    REFERENCE_IMAGE,
    REFERENCE_IMAGE_SAME_SIZE,
    UNSUPPORTED_MODEL,
    UNTESTED_MODEL,
)
from measure_endpoint_tests.test_utils import post_measure_endpoint


def test_wrong_measure_request_args():
    payload = json.dumps({
        "model_name": NR_MODEL,
        "input_data": INPUT_IMAGE,
    })
    headers = {
        "accept": "application/json",
        "content-type": "application/json"
    }
    r = requests.post(
        f"http://localhost:{PORT}/measure",
        headers=headers,
        data=payload
    )
    response = r.json()
    assert response["status"] == 422
    assert response["error_msg"] == "Wrong request!"
    print("test_wrong_measure_request_args passed!")


def test_model_not_implemented():
    response = post_measure_endpoint(
        metric_name=UNSUPPORTED_MODEL,
        input_data=INPUT_IMAGE
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{UNSUPPORTED_MODEL}' not supported by IQA-Pytorch project!"
    print("test_model_not_implemented passed!")


def test_model_not_tested():
    response = post_measure_endpoint(
        metric_name=UNTESTED_MODEL,
        input_data=INPUT_IMAGE
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{UNTESTED_MODEL}' not supported by containerized IQA-Pytorch project!"
    print("test_model_not_tested passed!")


def test_inception_score_input_not_folder():
    response = post_measure_endpoint(
        metric_name=INCEPTION_SCORE,
        input_data=INPUT_IMAGE
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{INCEPTION_SCORE}' requires input to be a folder!"
    print("test_inception_score_input_not_folder passed!")


def test_inception_score_inference():
    response = post_measure_endpoint(
        metric_name=INCEPTION_SCORE,
        input_data=INPUT_FOLDER
    )
    assert response["status"] == 200
    assert "inception_score_mean" in response["metric_value"].keys()
    assert "inception_score_std" in response["metric_value"].keys()
    print("test_inception_score passed!")


def test_inception_score_inference_kwargs():
    inference_kwargs = {
        "splits": 11,  # default 10
        "num_workers": 13,  # default 12
        "batch_size": 64,  # default 32
    }
    response = post_measure_endpoint(
        metric_name=INCEPTION_SCORE,
        input_data=INPUT_FOLDER,
        reference=REFERENCE_FOLDER,
        inference_kwargs=inference_kwargs,
    )
    assert response["status"] == 200
    assert "inception_score_mean" in response["metric_value"].keys()
    assert "inception_score_std" in response["metric_value"].keys()
    print("test_inception_score_inference_kwargs passed!")


def test_fid_score_input_not_folder():
    response = post_measure_endpoint(
        metric_name=FID_MODEL,
        input_data=INPUT_IMAGE,
        reference=REFERENCE_FOLDER,
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{FID_MODEL}' requires input to be a folder!"
    print("test_fid_score_input_not_folder passed!")


def test_fid_score_reference_not_folder():
    response = post_measure_endpoint(
        metric_name=FID_MODEL,
        input_data=INPUT_FOLDER,
        reference=REFERENCE_IMAGE,
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{FID_MODEL}' requires reference to be a folder!"
    print("test_fid_score_reference_not_folder passed!")


def test_fid_score_no_reference_folder_nor_dataset_name():
    response = post_measure_endpoint(
        metric_name=FID_MODEL,
        input_data=INPUT_FOLDER,
        reference=REFERENCE_IMAGE,
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"No reference dataset provided for '{FID_MODEL}'! Please choose a dataset_name or a folder."
    print("test_fid_score_no_reference_folder_nor_dataset_name passed!")


def test_fid_score_inference():
    response = post_measure_endpoint(
        metric_name=FID_MODEL,
        input_data=INPUT_FOLDER,
        reference=REFERENCE_FOLDER,
    )
    assert response["status"] == 200
    assert isinstance(response["metric_value"], float)
    print("test_fid_score_inference passed!")


def test_fid_score_inference_kwargs():
    inference_kwargs = {
        "mode": "clean",  # clean, legacy_pytorch, legacy_tensorflow
        "dataset_name": "FFHQ",
        "dataset_res": 1024,
        "dataset_split": "trainval70k",
    }
    response = post_measure_endpoint(
        metric_name=FID_MODEL,
        input_data=INPUT_FOLDER,
        inference_kwargs=inference_kwargs
    )
    assert response["status"] == 200
    assert isinstance(response["metric_value"], float)
    print("test_fid_score_inference_kwargs passed!")


def test_clipscore_input_is_not_a_file():
    response = post_measure_endpoint(
        metric_name=CLIPSCORE,
        input_data=INPUT_FOLDER,
        caption_list=["a dog", "a cat", "a horse"],
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{CLIPSCORE}' requires input to be a file!"
    print("test_clipscore_input_is_not_a_file passed!")


def test_clipscore_none_caption_list():
    response = post_measure_endpoint(
        metric_name=CLIPSCORE,
        input_data=INPUT_IMAGE,
        caption_list=None,
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{CLIPSCORE}' requires a non empty caption_list!"
    print("test_clipscore_none_caption_list passed!")


def test_clipscore_empty_caption_list():
    response = post_measure_endpoint(
        metric_name=CLIPSCORE,
        input_data=INPUT_IMAGE,
        caption_list=[],
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{CLIPSCORE}' requires a non empty caption_list!"
    print("test_clipscore_empty_caption_list passed!")


def test_clipscore():
    response = post_measure_endpoint(
        metric_name=CLIPSCORE,
        input_data=INPUT_IMAGE,
        caption_list=["a dog", "a cat", "a horse"],
    )
    assert response["status"] == 200
    assert "caption_scores" in response["metric_value"].keys()
    assert "min" in response["metric_value"].keys()
    assert "max" in response["metric_value"].keys()
    print("test_clipscore passed!")


def test_nr_metric_input_is_not_file():
    response = post_measure_endpoint(
        metric_name=NR_MODEL,
        input_data=INPUT_FOLDER,
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{NR_MODEL}' requires input to be a file!"
    print("test_nr_metric_input_is_not_file passed!")


def test_nr_metric():
    response = post_measure_endpoint(
        metric_name=NR_MODEL,
        input_data=INPUT_IMAGE,
    )
    assert response["status"] == 200
    assert isinstance(response["metric_value"], float)
    print("test_nr_metric passed!")


def test_same_size_fr_metric_reference_is_none():
    response = post_measure_endpoint(
        metric_name=FR_MODEL_SAME_SIZE,
        input_data=INPUT_IMAGE_SAME_SIZE,
        reference=None
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{FR_MODEL_SAME_SIZE}' requires a reference!"
    print("test_same_size_fr_metric_reference_is_none passed!")


def test_same_size_fr_metric_input_is_not_file():
    response = post_measure_endpoint(
        metric_name=FR_MODEL_SAME_SIZE,
        input_data=INPUT_FOLDER,
        reference=REFERENCE_IMAGE_SAME_SIZE
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{FR_MODEL_SAME_SIZE}' requires both input and reference to be files!"
    print("test_same_size_fr_metric_input_is_not_file passed!")


def test_same_size_fr_metric_reference_is_not_file():
    response = post_measure_endpoint(
        metric_name=FR_MODEL_SAME_SIZE,
        input_data=INPUT_IMAGE_SAME_SIZE,
        reference=INPUT_FOLDER
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{FR_MODEL_SAME_SIZE}' requires both input and reference to be files!"
    print("test_same_size_fr_metric_reference_is_not_file passed!")


def test_same_size_fr_metric_input_is_not_same_size():
    response = post_measure_endpoint(
        metric_name=FR_MODEL_SAME_SIZE,
        input_data=INPUT_IMAGE,
        reference=REFERENCE_IMAGE_SAME_SIZE
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{FR_MODEL_SAME_SIZE}' requires both input and reference images to have the same shape!"
    print("test_same_size_fr_metric_input_is_not_same_size passed!")


def test_same_size_fr_metric_reference_is_not_same_size():
    response = post_measure_endpoint(
        metric_name=FR_MODEL_SAME_SIZE,
        input_data=INPUT_IMAGE_SAME_SIZE,
        reference=INPUT_IMAGE
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{FR_MODEL_SAME_SIZE}' requires both input and reference images to have the same shape!"
    print("test_same_size_fr_metric_input_is_not_same_size passed!")


def test_same_size_fr_metric():
    response = post_measure_endpoint(
        metric_name=FR_MODEL_SAME_SIZE,
        input_data=INPUT_IMAGE_SAME_SIZE,
        reference=REFERENCE_IMAGE_SAME_SIZE
    )
    assert response["status"] == 200
    assert isinstance(response["metric_value"], float)
    print("test_same_size_fr_metric passed!")


def test_fr_metric_reference_is_none():
    response = post_measure_endpoint(
        metric_name=FR_MODEL,
        input_data=INPUT_IMAGE,
        reference=None
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{FR_MODEL}' requires a reference!"
    print("test_fr_metric_reference_is_none passed!")


def test_fr_metric_input_is_not_file():
    response = post_measure_endpoint(
        metric_name=FR_MODEL,
        input_data=INPUT_FOLDER,
        reference=REFERENCE_IMAGE
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{FR_MODEL}' requires both input and reference to be files!"
    print("test_fr_metric_input_is_not_file passed!")


def test_fr_metric_reference_is_not_file():
    response = post_measure_endpoint(
        metric_name=FR_MODEL,
        input_data=INPUT_IMAGE,
        reference=REFERENCE_FOLDER
    )
    assert response["status"] == 400
    assert response["error_msg"] == f"Metric '{FR_MODEL}' requires both input and reference to be files!"
    print("test_fr_metric_reference_is_not_file passed!")


def test_fr_metric():
    response = post_measure_endpoint(
        metric_name=FR_MODEL,
        input_data=INPUT_IMAGE,
        reference=REFERENCE_IMAGE
    )
    assert response["status"] == 200
    assert isinstance(response["metric_value"], float)
    print("test_fr_metric passed!")
