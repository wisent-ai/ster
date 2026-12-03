//! How image input fails (src/model/vision/, src/runtime/image/): a
//! checkpoint without a tower, its preprocessing file absent, an image that
//! does not decode, and image tokens that do not match the images.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

pub static ABSENT: Cause = Cause {
    id: "absent",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading {count} image(s) with {model}",
    cause: "{model}'s config states no vision_config, or it is not a Llama-layout decoder, so it has no vision tower to read an image with",
    observed: "images: {count}; vision tower: absent",
    remedy: "drop the images, or load a checkpoint that states vision_config and image_token_id and stores vision_tower.* and multi_modal_projector.* (docs/guide/models/vision.md)",
    test: "tests/runtime/images/place.rs::runtime_images_place_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static PREPROCESSOR_ABSENT: Cause = Cause {
    id: "preprocessor-absent",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading {role} {path}",
    cause: "the model's config states vision_config, and {path} does not exist: a vision-language checkpoint states its image preprocessing beside config.json",
    observed: "{path}: {state}; {parent}",
    remedy: "write preprocessor_config.json into the checkpoint directory as docs/guide/models/vision.md states it, or load the checkpoint's text decoder without its vision_config",
    test: "tests/models/vision/preprocess.rs::models_vision_preprocess_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static IMAGE_UNDECODABLE: Cause = Cause {
    id: "image-undecodable",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "decoding the image {path}",
    cause: "{path} is not a PNG or JPEG image of 8-bit samples: {error}",
    observed: "{path}: {error}",
    remedy: "convert the image to an 8-bit PNG (for example `magick {path} -depth 8 image.png`) and pass that file",
    test: "tests/models/vision/preprocess.rs::models_vision_preprocess_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static TOKEN_IN_TEXT: Cause = Cause {
    id: "token-in-text",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "placing {placed} image token(s) before the prompt",
    cause: "the prompt's text encodes to the image token {token} {found} time(s), at position(s) {positions}, and Ster places every image token itself; a token the text spells would take an image's features without an image",
    observed: "image token: {token}; found in the text: {found}; at: {positions}",
    remedy: "remove the image token's text from the prompt; each image passed is placed before the prompt by itself",
    test: "tests/runtime/images/place.rs::runtime_images_place_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static TOKENS_UNMATCHED: Cause = Cause {
    id: "tokens-unmatched",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "splicing image features into the token embeddings",
    cause: "the pass holds {positions} position(s) of image token {token}, and the images given with it have {rows} feature rows: every image token takes exactly one row",
    observed: "image-token positions: {positions}; feature rows: {rows}",
    remedy: concat!("report it at https://github.com/", crate::own_owner_repository!(), "/issues with the model and the command: ", crate::own_name!(), " places one run of image tokens per image, so this is a defect of ", crate::own_name!(), ", not of the images"),
    test: "tests/models/vision/tower.rs::models_vision_tower_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static IMAGES_UNREAD: Cause = Cause {
    id: "images-unread",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading example {index} of {label} to {purpose}",
    cause: "example {index} names {count} image(s), and {purpose} scores text only: its passes hand the model no image features, so the image tokens would be read as text",
    observed: "example {index}: images {images}",
    remedy: concat!("drop the images from the examples to {purpose} them as text, or train on them with `", crate::own_program!(), " tune sft`, which reads them"),
    test: "tests/tuning/images.rs::tuning_images_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static UNTRAINABLE: Cause = Cause {
    id: "untrainable",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "{step} vision adapters on the {part} of {model}",
    cause: "{model}'s config states no vision_config, so it has no {part} for an adapter to sit beside",
    observed: "vision adapters: {part}; vision tower: absent",
    remedy: "train or attach the adapter on the vision-language checkpoint it was made for, or train without --train-vision",
    test: "tests/tuning/vision_adapters.rs::tuning_vision_adapters_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static FULL_UNADAPTED: Cause = Cause {
    id: "full-unadapted",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "placing {part} adapters for {subject}",
    cause: "a full-parameter run trains the decoder's own weights and places no adapter, so --train-vision {part} would train nothing",
    observed: "full: true; train-vision: {part}",
    remedy: "drop --full and give --rank and --alpha to train adapters on the image path, or drop --train-vision",
    test: "tests/tuning/vision_adapters.rs::tuning_vision_adapters_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static MODULE_UNKNOWN: Cause = Cause {
    id: "module-unknown",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "placing the vision adapter on {module}",
    cause: "the adapter adapts {module}, and {place} has no such projection: the adapter was trained on a tower of another depth or layout",
    observed: "{place}: {known}",
    remedy: "attach or merge the adapter into the checkpoint it was trained on",
    test: "tests/tuning/vision_adapters.rs::tuning_vision_adapters_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static UNEXPORTABLE: Cause = Cause {
    id: "unexportable",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "{step} an adapter with {count} vision module(s), the first {module}",
    cause: "the format has a place for the decoder's adapters and none for the image path's, so writing it would drop {count} trained pair(s) without a word",
    observed: "vision modules: {count}; first: {module}",
    remedy: concat!("merge the adapter into the checkpoint with `", crate::own_program!(), " tune merge`, which folds the vision adapters in too, or train without --train-vision"),
    test: "tests/tuning/vision_adapters.rs::tuning_vision_adapters_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static PAIR_IMAGES_UNREAD: Cause = Cause {
    id: "pair-images-unread",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading pair {index} of {label} to {purpose}",
    cause: "pair {index} names {count} image(s), and {purpose} reads text only: its passes hand the model no image features, so the image tokens would be read as text",
    observed: "pair {index}: images {images}",
    remedy: concat!("drop the images from the pairs to {purpose} on their text, or train on them with `", crate::own_program!(), " tune dpo` or `", crate::own_program!(), " tune reward`, which read them"),
    test: "tests/tuning/pair_images.rs::tuning_pair_images_refuses_what_it_cannot_do_and_does_the_rest",
};

pub static PROMPT_IMAGES_UNREAD: Cause = Cause {
    id: "prompt-images-unread",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading prompt {index} of the prompt set to {purpose}",
    cause: "prompt {index} names {count} image(s), and {purpose} reads its prompts as text only: no image features reach the model, so the image tokens would be read as text",
    observed: "prompt {index}: images {images}",
    remedy: concat!("drop the images from the prompts to {purpose} them as text, or train on them with `", crate::own_program!(), " tune grpo`, which reads them"),
    test: "tests/tuning/pair_images.rs::tuning_pair_images_refuses_what_it_cannot_do_and_does_the_rest",
};

/// Reading images into a vision-language model.
pub static VISION: Operation = Operation {
    id: "ster.model.vision",
    entries: &[],
    uses: &[&super::super::file::FILE],
    summary: "read images into a Wisent vision-language checkpoint: its preprocessing file, the image files, and the image tokens their features replace",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &ABSENT,
        &PREPROCESSOR_ABSENT,
        &IMAGE_UNDECODABLE,
        &TOKEN_IN_TEXT,
        &TOKENS_UNMATCHED,
        &IMAGES_UNREAD,
        &UNTRAINABLE,
        &FULL_UNADAPTED,
        &MODULE_UNKNOWN,
        &UNEXPORTABLE,
        &PAIR_IMAGES_UNREAD,
        &PROMPT_IMAGES_UNREAD,
    ],
};
