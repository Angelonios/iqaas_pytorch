
import json

import requests

from measure_endpoint_tests.test_data import PORT


def container_running():
    r = requests.get(f"http://localhost:{PORT}/version")
    return r.status_code == 200


def post_measure_endpoint(metric_name, input_data, reference=None, caption_list=None, metric_kwargs=None, inference_kwargs=None):
    payload = json.dumps({
        "metric": {
            "name": metric_name,
            "as_loss": False,
            "kwargs": metric_kwargs
        },
        "inference": {
            "input": input_data,
            "reference": reference,
            "caption_list": caption_list,
            "kwargs": inference_kwargs,
        }
    })
    headers = {
        "accept": "application/json",
        "content-type": "application/json"
    }
    response = requests.post(
        f"http://localhost:{PORT}/measure",
        headers=headers,
        data=payload
    )
    return response.json()
