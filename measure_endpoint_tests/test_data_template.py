UNSUPPORTED_MODEL = "made_up_model"
UNTESTED_MODEL = "liqe_mix"  # "compare2score", "qalign", etc.
INCEPTION_SCORE = "inception_score"
FID_MODEL = "fid"  # "fid_dinov2", "sfid"
CLIPSCORE = "clipscore"
NR_MODEL = "brisque"  # arniqa, laion_aes, qualiclip, etc.
FR_MODEL_SAME_SIZE = "ssim"  # dists, lpips, psnr, etc.
FR_MODEL = "ahiq"  # ckdn, deepdc, gmsd, wadiqam_fr

# Note: make sure to put host facing port of the container
PORT = 8080
# Note: make sure you set paths that are valid in the container!
INPUT_IMAGE = "/dataset/image_a.jpg"
INPUT_FOLDER = "/dataset"
REFERENCE_IMAGE = "/reference_dataset/image_a.jpg"
REFERENCE_FOLDER = "/reference_dataset"
# make sure both images have same shape!
INPUT_IMAGE_SAME_SIZE = "/dataset/image_a_500x500.jpg"
REFERENCE_IMAGE_SAME_SIZE = "/reference_dataset/image_a_500x500.jpg"
