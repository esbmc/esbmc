use std::error::Error;

// Unlike `{}`, `{:?}` quotes the text.
fn main() {
    let error: Box<dyn Error + Send + Sync> = "a\"b".into();
    assert!(format!("{error}") == "a\"b");
    let text = format!("{error:?}");
    assert!(text == "\"a\\\"b\"");
}
