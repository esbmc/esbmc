use std::error::Error;
use std::fmt;
use std::num::TryFromIntError;

#[derive(Debug)]
struct Config(TryFromIntError);
impl fmt::Display for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("bad value")
    }
}
impl Error for Config {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.0)
    }
}
// The chain of causes, as error reports print it.
fn main() {
    let config = Config(u8::try_from(256u16).unwrap_err());
    let error: &dyn Error = &config;
    assert!(error.to_string() == "bad value");
    let source = error.source().unwrap();
    assert!(source.source().is_none());
    let text = source.to_string();
    assert!(text == "out of range integral type conversion attempted");
}
