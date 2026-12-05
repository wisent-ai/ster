use tokenizery::{
    AddedToken, decoders::DecoderWrapper, normalizers::NormalizerWrapper,
    pre_tokenizers::PreTokenizerWrapper, processors::PostProcessorWrapper,
};
use dane::{FromData, Value};

#[derive(FromData)]
#[data(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Declaration {
    pub(super) unknown_token: String,
    pub(super) model_tokens: Vec<ModelToken>,
    #[data(deserialize_with = "added_tokens")]
    pub(super) added_tokens: Vec<AddedToken>,
    pub(super) pipeline: Pipeline,
    pub(super) verification: Verification,
}

#[derive(FromData)]
#[data(deny_unknown_fields)]
pub(super) struct ModelToken {
    pub(super) content: String,
}

// External AddedToken schema identities, retained rather than counted as
// removed classifiers. No caller-supplied ID or unknown flag may disappear.
// https://docs.rs/tokenizers/0.22.2/tokenizers/struct.AddedToken.html
#[derive(FromData)]
#[data(deny_unknown_fields)]
struct NativeAddedToken {
    content: String,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
    special: bool,
}

fn added_tokens(value: &Value) -> Result<Vec<AddedToken>, dane::Error> {
    let Value::Array(items) = value else {
        return Err(dane::Error::invalid_type(value, "an array of complete native added-token declarations"));
    };
    items
        .iter()
        .enumerate()
        .map(|(at, item)| {
            let native = NativeAddedToken::from_data(item).map_err(|error| error.in_field(format!("[{at}]")))?;
            Ok(AddedToken {
                content: native.content,
                single_word: native.single_word,
                lstrip: native.lstrip,
                rstrip: native.rstrip,
                normalized: native.normalized,
                special: native.special,
            })
        })
        .collect()
}

// Each native stage must be stated, including explicit null when not wanted.
// An ordinary Option field would also accept omission. The stages are the
// tokenizer library's own types, which read themselves from the document.
fn required_stage<T: FromData>(value: &Value) -> Result<Option<T>, dane::Error> {
    Option::<T>::from_data(value)
}

#[derive(FromData)]
#[data(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Pipeline {
    #[data(deserialize_with = "required_stage")]
    pub(super) normalizer: Option<NormalizerWrapper>,
    #[data(deserialize_with = "required_stage")]
    pub(super) pre_tokenizer: Option<PreTokenizerWrapper>,
    #[data(deserialize_with = "required_stage")]
    pub(super) post_processor: Option<PostProcessorWrapper>,
    #[data(deserialize_with = "required_stage")]
    pub(super) decoder: Option<DecoderWrapper>,
}

#[derive(FromData)]
#[data(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Verification {
    pub(super) text: String,
    pub(super) add_special_tokens: bool,
    pub(super) skip_special_tokens: bool,
}
