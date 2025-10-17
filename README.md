# IQAaaS - Image Quality Assessment as a Service

## Image Quality Assessment Library - IQA-Pytorch

The [IQA-Pytorch project](https://github.com/chaofengc/IQA-PyTorch), also known as [pyiqa package](https://pypi.org/project/pyiqa/) by [Chaofeng Chen](https://github.com/chaofengc) is a toolbox containing a large set of image quality assessment (IQA) metrics.  

Normally these metrics are developed in context of research and are not usually ready to use in regular development, nor production. [Pyiqa](https://github.com/chaofengc/IQA-PyTorch) is a framework, that enables usage of these metrics for anyone!  

To learn more about IQA metrics, and how to use them, please refer to the [IQA-Pytorch project documentation](https://iqa-pytorch.readthedocs.io/en/latest/), which includes links to research papers and even original metric source code.  
Make sure to check out also [Awesome Image Quality Assessment](https://github.com/chaofengc/Awesome-Image-Quality-Assessment)!

## Containerization of pyiqa

The goal of this repo to provide a containerized version of [pyiqa package](https://github.com/chaofengc/IQA-PyTorch). Currently the package has been wrapped with **FastAPI** and then containerized with **Docker**.  

This allows a **quick and easy install** of [pyiqa](https://github.com/chaofengc/IQA-PyTorch) package on any machine.  

It also enables integration of [pyiqa](https://github.com/chaofengc/IQA-PyTorch) into large systems **without the risk of having dependency conflict**.  

The side benefit of having containerized pytorch applications is also **easy memory management**.

## Supported Pyiqa Features

### IQA Measurement

The main use case of this containerized package is **to provide IQA measurement capabilities**. That is why currently this project supports **only** ***inference***.

Almost all of the metrics available in [pyiqa](https://github.com/chaofengc/IQA-PyTorch) can be used for measurement. Additionally you can also **pass custom options for inference**.  

The only unavailable metrics for now are the following, or any recently added metrics.

```
compare2score, qalign, qalign_4bit, qalign_8bit, liqe_mix
```

### Overview of other Pyiqa Features

The following table maps out supported features of [pyiqa](https://github.com/chaofengc/IQA-PyTorch).

| Pyiqa Feature                       | Containerized Support |  
|-------------------------------------|-----------------------|
| Inference with file paths           | ✅                    |
| Inference with tensors<sup>*</sup>  | ❌                    |
| Inference with custom options       | ✅                    |    
| Inference with custom metrics       | ❌                    |
| Loading datasets<sup>**</sup>       | ❌                    |
| Performance benchmarking            | ❌                    |
| Training                            | ❌                    |

**\*** Currently **Inference with tensors** is not implemented, because the [pyiqa](https://github.com/chaofengc/IQA-PyTorch) package has the capability to transform input to tensors if needed.  
**\*\*** Although there is no direct API endpoint for **Loading datasets**, you can still load them via custom inference options (eg. with `fid` metric you can download a dataset as a reference).

### Additional Notes About Supported Features:
- The container has basic memory management, which helps avoid memory leaks.
- The project was tested only on Linux.
- **So far this project hasn't been validated in real production environment!!!**

# Quickstart

## Clone project
Clone this repo on your host machine and go to the root folder.

```bash
git clone https://github.com/Angelonios/iqaas_pytorch.git
cd iqaas_pytorch/
```

## Docker

Then configure your environment, build the image and run the container...  

You can do this with plain docker.

```bash
# image dataset path
export DATASET=/home/<user>/dataset

# host cache folders
export TORCH_CACHE_HOST=/home/<user>/.cache/torch/hub
export HF_CACHE_HOST=/home/<user>/.cache/huggingface
export CLIP_CACHE_HOST=/home/<user>/.cache/clip

#docker cache folders
export TORCH_CACHE_DOCK=/home/appuser/.cache/torch/hub
export HF_CACHE_DOCK=/home/appuser/.cache/huggingface
export CLIP_CACHE_DOCK=/home/appuser/.cache/clip

docker build . -t pyiqa_image

docker run --name=pyiqa_container -p 8080:80 --gpus=all \
--mount type=bind,src=$DATASET,dst=$DATASET,ro \
--mount type=bind,src=$TORCH_CACHE_HOST,dst=$TORCH_CACHE_DOCK \
--mount type=bind,src=$HF_CACHE_HOST,dst=$HF_CACHE_DOCK \
--mount type=bind,src=$CLIP_CACHE_HOST,dst=$CLIP_CACHE_DOCK \
pyiqa_image
```

## Docker Compose

Or you can use docker compose...  

Create a `.env` file in the project root folder. 

```yaml
# image dataset path
DATASET=/home/<user>/dataset

# host cache folders
TORCH_CACHE_HOST=/home/<user>/.cache/torch/hub
HF_CACHE_HOST=/home/<user>/.cache/huggingface
CLIP_CACHE_HOST=/home/<user>/.cache/clip

#docker cache folders
TORCH_CACHE_DOCK=/home/appuser/.cache/torch/hub
HF_CACHE_DOCK=/home/appuser/.cache/huggingface
CLIP_CACHE_DOCK=/home/appuser/.cache/clip
```
And then create also a `docker-compose.yaml` file.

```yaml
services:
  pyiqa:
    container_name: pyiqa_container
    build:
      context: .
      dockerfile: Dockerfile
    image: pyiqa_image
    ports:
      - "8080:80"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    volumes:
      - ${DATASET}:${ASSETS}:ro
      - ${TORCH_CACHE_HOST}:${TORCH_CACHE_DOCK}
      - ${HF_CACHE_HOST}:${HF_CACHE_DOCK}
      - ${CLIP_CACHE_HOST}:${CLIP_CACHE_DOCK}
```

And finally run docker compose from the root folder of the project

```bash
docker compose up -d
```

## Notes on the mounting
[Pyiqa](https://pypi.org/project/pyiqa/) is designed to work with image files, that is why you are mounting your `DATASET` directly to the container. The `ro` (read-only) option has been set, avoid any changes to your dataset.

Aside from images, [pyiqa](https://pypi.org/project/pyiqa/) also needs weight files (neural network parameters) to calculate the quality metrics of your images.  

[Pyiqa](https://pypi.org/project/pyiqa/) can automatically download them, but if you want to avoid re-downloading them every time you create a new container, you should mount the following folders:
- pytorch cache
- huggignface cache
- openai clip cache

*Note*: You might need to create these folders on your host before creating the container, if you don't already have them.  
*Note*: The container is ran with user `appuser` instead of with `root`, that is why the cache folders are in `/home/appuser`.  
*Note*: The `readonly`, or `ro` option is not included for the cache paths mounts to allow the container to persist weights downloaded from the torch hub. 

# API Usage
Once the container has been started, you can open your browser and go to `localhost:8080/docs` to see & test the endpoints for yourself.

## Endpoints Overview

- `GET /version` - pyiqa version
- `GET /list_models` - list of IQA models
- `GET /default_model_configs` - list of default configurations for each IQA model
- `GET /default_model_config/{model_name}` - default configuration for a specific IQA model
- `POST /measure` - endpoint that does the IQA on provided images or image datasets (returns measurement results).  

Successful `/measure` requests will return JSON objects, that will have the following attributes:

- `metric_name` - the name of the metric you have used
- `metric_value` - the result of quality measurement
- `lower_better` - indicator for results interpretation (false = lower is better, and vice versa)
- `score_range` - expected result range for used quality metric

Unsuccessful requests will return JSON objects with `status codes` and `error messages`.

## Measure Endpoint Parameters

Currently `/measure` endpoint handles measurement with most of the metrics available in pyiqa package.  

That being said, one must understand how to use each metric, in order to provide the correct parameters.  

The the parameters are expected to be in a request body. Below you can see the pydantic model of the request body. 

```python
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
```

`MetricArguments` are used for metric construction. Since this project supports only **inference** and **not training**, you should use `MetricArguments` only to provide the metric `name`.

`InferenceArguments` are used for inference. As you can see, the only mandatory attribute is `input`, but depending on the chosen metric `name` other attributes of `InferenceArguments` might be required.

In the next sections a simple overview of metrics is provided, to guide you in using the `/measure` endpoint (especially to know how to setup `InferenceArguments`).

# Examples

If you wish to see examples of usage of IQA metrics you can either have a look at [this section](#measure-endpoint-deepdive), or you can have a look at file `./test.py` and it's dependencies. It was used to thoroughly verify the `/measure` endpoint.

## Test configuration

If you would like to run the tests here is how to configure them. You need to have python installed on you host machine. The tests use only `requests` and `json` packages.

1. copy `./measure_endpoint_tests/test_data_template.py` to `./measure_endpoint_tests/test_data.py`
2. Pick any images/folders that have been **mounted** on you container and set these env variables accordingly
- `PORT` - set the host facing port of your container (eg. `8080`) 
- `INPUT_IMAGE` - should be a **path to any image**.
- `INPUT_FOLDER` - should be a **path to any image folder**
- `REFERENCE_IMAGE` should be a **path to any image** (ideally different from `INPUT_IMAGE`)
- `REFERENCE_FOLDER` should be a **path to any image folder** (ideally different from `INPUT_FOLDER`)
- `INPUT_IMAGE_SAME_SIZE` should be a **path to an image with a given size** (eg. 500x500)
- `REFERENCE_IMAGE_SAME_SIZE` should be a **path to an image with the same size** (eg. 500x500)
3. Start the container and run the tests using `python tests.py`

# Measure Endpoint Deep Dive

## No reference (NR) mode metrics

*NR metric mode* means that the calculation of quality scores of the input images **don't need reference images**. 

These metrics expect metric `name` and `input` to be provided (although there are a few exceptions). The `input_data` should contain an image path. Example payload:

```python
{
  "metric": {
    "name": "brisque",
  },
  "inference": {
    "input": "/path/to/image.jpg",
  },
}
```

 The following models have this mode:

```
arniqa, arniqa-clive, arniqa-csiq, arniqa-flive, arniqa-kadid, arniqa-live, arniqa-spaq, arniqa-tid, brisque, brisque_matlab, clipiqa, clipiqa+, clipiqa+_rn50_512, clipiqa+_vitL14_512, clipscore, cnniqa, dbcnn, entropy, hyperiqa, ilniqe, laion_aes, liqe, maniqa, maniqa-kadid, maniqa-pipal, musiq, musiq-ava, musiq-paq2piq, musiq-spaq, nima, nima-koniq, nima-spaq, nima-vgg16-ava, niqe, niqe_matlab, nrqm, paq2piq, pi, piqe, qualiclip, qualiclip+, qualiclip+-clive, qualiclip+-flive, qualiclip+-spaq, topiq_iaa, topiq_iaa_res50, topiq_nr, topiq_nr-face, topiq_nr-face-v1, topiq_nr-flive, topiq_nr-spaq, topiq_nr_swin-face, tres, tres-flive, unique, uranker, wadiqam_nr
```

There are few *NR mode metric* models, which handle inputs differently...

### Inception Score
Metric `inception_score` expects `input` to include path to a **folder** with images. Example payload:

```python
{
  "metric": {
    "name": "inception_score",
  },
  "inference": {
    "input": "/path/to/image_folder",
  },
}
```

### Fréchet inception distance

This group of metrics is the only kind of NR metrics that expects both `input` and `reference`. Both of these parameters should be **folder** paths. Example payload:

```python
{
  "metric": {
    "name": "fid", # fid_dinov2, sfid
  },
  "inference": {
    "input": "/path/to/image_folder_a",
    "reference": "/path/to/image_folder_b",
  },
}
```

You can also omit `reference` and instead use `dataset_name` to download a public dataset as a reference folder like so:

```python
{
  "metric": {
    "name": "fid", # fid_dinov2, sfid
  },
  "inference": {
    "input": "/path/to/image_folder_a",
    "kwargs": 
    {
      "dataset_name": "dataset_x",
    },
  }
}
```

*Note*: These metrics are not considered **FR**, because they compare a whole dataset against another dataset. Typical **FR** metric compares every input image with a corresponding reference image.

### Clip Score

Metric `clipscore` expects `input` to be **image** path and `caption_list` to be a non-empty list of captions. Example payload:  

```python
{
  "metric": {
    "name": "clipscore",
  },
  "inference": {
    "input": "/path/to/image_of_a_cat.jpg",
    "caption_list": ["a dog", "a cat", "a horse"],
  }
}
```

*Note*: This metric compares an image against each caption in the list and returns score for each of the captions indicating, which captions describe the image better.

### Untested NR metrics

The following metrics weren't tested, thus are not supported by this project. However these metrics should work outside the container (using plain pyiqa).
  
```
compare2score, qalign, qalign_4bit, qalign_8bit, liqe_mix
```

## Full reference (FR) mode metrics

*FR metric mode* means that calculation of quality scores of input images **requires corresponding reference images**.

For these metrics, you must provide metric `name`, `input` as well as `reference`. `input` and `reference` should contain **image** paths for **all of FR metrics**! Example payload:  

```python
{
  "metric": {
    "name": "clipscore",
  },
  "inference": {
    "input": "/path/to/image_a.jpg",
    "reference": "/path/to/image_b.jpg",
  }
}
```

The majority of `FR mode metrics` require that provided images (`input_data` and `reference`) **have the same dimensions (shape)**, in order to calculate the quality scores. Here is the list of these metrics:  

```
cw_ssim, dists, fsim, lpips, lpips+, lpips, lpips-vgg, lpips-vgg+, mad, ms_ssim, msswd, nlpd, pieapp, psnr, psnry, ssim, ssimc, stlpips, stlpips-vgg, topiq_fr, topiq_fr-pipal, vif, vsi
```

These are the `FR mode metrics`, which don't require the provided images to have the same dimensions (shape).

```
ahiq, ckdn, deepdc, gmsd, wadiqam_fr
```
