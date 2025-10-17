from measure_endpoint_tests.test_utils import container_running
from measure_endpoint_tests.tests import (
    test_clipscore,
    test_clipscore_empty_caption_list,
    test_clipscore_input_is_not_a_file,
    test_clipscore_none_caption_list,
    test_fid_score_inference,
    test_fid_score_inference_kwargs,
    test_fid_score_input_not_folder,
    test_fid_score_reference_not_folder,
    test_fr_metric,
    test_fr_metric_input_is_not_file,
    test_fr_metric_reference_is_none,
    test_fr_metric_reference_is_not_file,
    test_inception_score_inference,
    test_inception_score_input_not_folder,
    test_inception_score_inference_kwargs,
    test_model_not_implemented,
    test_model_not_tested,
    test_nr_metric,
    test_nr_metric_input_is_not_file,
    test_same_size_fr_metric,
    test_same_size_fr_metric_input_is_not_file,
    test_same_size_fr_metric_input_is_not_same_size,
    test_same_size_fr_metric_reference_is_none,
    test_same_size_fr_metric_reference_is_not_file,
    test_same_size_fr_metric_reference_is_not_same_size,
    test_wrong_measure_request_args,
)


if container_running():
    test_wrong_measure_request_args()
    test_model_not_implemented()
    test_model_not_tested()
    test_inception_score_input_not_folder()
    test_inception_score_inference()
    test_inception_score_inference_kwargs()
    test_fid_score_input_not_folder()
    test_fid_score_reference_not_folder()
    test_fid_score_inference()
    test_fid_score_inference_kwargs()
    test_clipscore_input_is_not_a_file()
    test_clipscore_none_caption_list()
    test_clipscore_empty_caption_list()
    test_clipscore()
    test_nr_metric_input_is_not_file()
    test_nr_metric()
    test_same_size_fr_metric_reference_is_none()
    test_same_size_fr_metric_input_is_not_file()
    test_same_size_fr_metric_reference_is_not_file()
    test_same_size_fr_metric_input_is_not_same_size()
    test_same_size_fr_metric_reference_is_not_same_size()
    test_same_size_fr_metric()
    test_fr_metric_reference_is_none()
    test_fr_metric_input_is_not_file()
    test_fr_metric_reference_is_not_file()
    test_fr_metric()

else:
    print("Container not online!")
