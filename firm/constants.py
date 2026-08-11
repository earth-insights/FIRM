"""Project-wide constants."""

from __future__ import annotations

# Qwen's merge ratio is independent of the codebook output resolution.
MERGE_R: int = 2
DEFAULT_CODEBOOK_R: int = 2


def codebook_size(r: int = DEFAULT_CODEBOOK_R) -> int:
    """Number of codes for an r x r binary sub-grid: ``2 ** (r * r)``."""
    return 2 ** (r * r)


def code_token_str(value: int, r: int = DEFAULT_CODEBOOK_R) -> str:
    """Map a code value to its row-major MSB-first literal token."""
    n_bits = r * r
    return "<M" + format(value, f"0{n_bits}b") + ">"


def make_code_tokens(r: int = DEFAULT_CODEBOOK_R) -> list[str]:
    """Ordered list of the ``2**(r*r)`` code-token literals: index == code value."""
    return [code_token_str(v, r) for v in range(codebook_size(r))]


# Runtime code must use the factories when ``codebook_r`` is not the default.
CODEBOOK_SIZE: int = codebook_size(DEFAULT_CODEBOOK_R)
CODE_TOKENS: list[str] = make_code_tokens(DEFAULT_CODEBOOK_R)

SEG_TOKEN: str = "[SEG]"
MASK_TOKEN: str = "[MASK]"

PHRASE_OPEN: str = "<p>"
PHRASE_CLOSE: str = "</p>"


def make_new_special_tokens(r: int = DEFAULT_CODEBOOK_R) -> list[str]:
    """Return ``[SEG]``, ``[MASK]`` and all code tokens for ``r``."""
    return [SEG_TOKEN, MASK_TOKEN] + make_code_tokens(r)


NEW_SPECIAL_TOKENS: list[str] = make_new_special_tokens(DEFAULT_CODEBOOK_R)

QWEN_IMAGE_TOKEN_ID: int = 151655
QWEN_VIDEO_TOKEN_ID: int = 151656
QWEN_VISION_START_TOKEN_ID: int = 151652
QWEN_VISION_END_TOKEN_ID: int = 151653
QWEN_VOCAB_SIZE: int = 151936
# Larger codebooks exceed the spare vocabulary rows and require resizing.
QWEN_TOKENIZER_OCCUPIED: int = 151669

SYSTEM_PROMPT: str = (
    "You are a remote-sensing vision-language assistant. When asked to locate "
    "or segment a target, wrap each target phrase in <p> </p> tags and place a "
    "segmentation trigger token immediately after each target phrase."
)

REFERRING_SYSTEM_PROMPT: str = (
    "You are a remote-sensing vision-language assistant. Given an image and a "
    "referring instruction that describes a single target, reply briefly and "
    "place the segmentation trigger token [SEG] in your answer to segment that "
    "target."
)

QUESTION_TEMPLATE_DEFAULT: str = "<image><refer>"

EARTHREASON_QUESTION_TEMPLATE: str = (
    "This is an image <image>, Please doing Reasoning Segmentation "
    "according to the following instruction:\n<refer>"
)

EARTHREASON_SEG_SUFFIX: str = " The corresponding region is [SEG]."

EARTHREASON_NO_TARGET: str = "There is no target object in the image."

DRSEG_SYSTEM_PROMPT: str = (
    "You are a drone-view vision-language assistant. Given an image and a "
    "reasoning-segmentation instruction that identifies a single target, reason "
    "about the target, give a brief answer, and append a segmentation trigger "
    "token at the end of your answer to segment that target."
)

DRSEG_FILTER_IDS: dict[str, frozenset[str]] = {}

_LEGACY_REFERRING_QUESTION_TEMPLATE: str = (
    "This is an image <image>, Please doing Referring Segmentation "
    "according to the following instruction:\n<refer>"
)
_LEGACY_REFERRING_ANSWER_TEMPLATES: list[str] = [
    f"It is {SEG_TOKEN}.",
    f"Sure, {SEG_TOKEN}.",
    f"Sure, it is {SEG_TOKEN}.",
    f"Sure, the segmentation result is {SEG_TOKEN}.",
]

REFER_SEG_PLACEHOLDER: str = "[class_name]"

REFER_SEG_SYSTEM_PROMPT: str = (
    "You are a vision-language assistant for referring image segmentation. Given "
    "an image and an expression that refers to a single object, reply briefly and "
    "place the segmentation trigger token [SEG] in your answer to segment the "
    "referred object."
)

REFER_SEG_QUESTION_TEMPLATES: list[str] = [
    "Please segment only the [class_name] in the image.",
    "Can you segment the [class_name] in the image?",
    "Where is the [class_name] in this picture? Please respond with segmentation mask.",
    "Where is '[class_name]' in this image? Please output segmentation mask.",
    "Could you provide the segmentation mask for '[class_name]' in this image?",
    "Please segment the image and highlight '[class_name]'.",
]

REFER_SEG_ANSWER_TEMPLATES: list[str] = [
    "Sure, here is the segmentation mask for '[class_name]':",
    "Here is the segmentation map focusing on the [class_name]:",
    "Here is the segmentation mask highlighting the [class_name]:",
    "The segmentation map for '[class_name]' is:",
    "The segmentation mask for '[class_name]' is shown below:",
    "Sure, Here's the segmentation of the [class_name]:",
    "Sure, the segmented output for '[class_name]' is:",
    "Certainly, the segmentation map for '[class_name]' is:",
    "Certainly, here is the segmentation mask for '[class_name]':",
    "The segmentation mask for '[class_name]' is shown below:",
]

REFER_SEG_TRAIN_SPECS: list[tuple[str, str]] = [
    ("refclef", "unc"),
    ("refcoco", "unc"),
    ("refcoco+", "unc"),
    ("refcocog", "umd"),
]

REFER_SEG_EVAL_SPLIT_SPECS: dict[str, tuple[str, str, str]] = {
    "refcoco_unc_val":    ("refcoco",  "unc", "val"),
    "refcoco_unc_testA":  ("refcoco",  "unc", "testA"),
    "refcoco_unc_testB":  ("refcoco",  "unc", "testB"),
    "refcoco+_unc_val":   ("refcoco+", "unc", "val"),
    "refcoco+_unc_testA": ("refcoco+", "unc", "testA"),
    "refcoco+_unc_testB": ("refcoco+", "unc", "testB"),
    "refcocog_umd_val":   ("refcocog", "umd", "val"),
    "refcocog_umd_test":  ("refcocog", "umd", "test"),
}

REFER_SEG_SPLIT_GROUPS: dict[str, list[str]] = {
    "all": list(REFER_SEG_EVAL_SPLIT_SPECS.keys()),
    "val": ["refcoco_unc_val", "refcoco+_unc_val", "refcocog_umd_val"],
    "test": ["refcoco_unc_testA", "refcoco_unc_testB",
             "refcoco+_unc_testA", "refcoco+_unc_testB", "refcocog_umd_test"],
}

LASERS_TEST_SPLITS: list[str] = [
    "test_sematic_level",  # Dataset filename uses this spelling.
    "test_part_level",
    "test_instance_level",
    "test_implicit",
    "test_multi_cate",
    "test_short_query",
    "test_explicit",
    "test_long_query",
    "test_single_cate",
]
