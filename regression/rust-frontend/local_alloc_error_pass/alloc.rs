// The crate is named `alloc`: its error is not the one of `Box::<dyn Error>::from`.
use std::fmt;

struct StringError(String);
impl fmt::Display for StringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error: {}", self.0)
    }
}
fn main() {
    let error = StringError(String::from("text"));
    assert!(error.to_string() == "error: text");
}
