use std::fmt::{self, Write};

struct Fails(bool);
impl fmt::Debug for Fails {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("x")?;
        if self.0 {
            Err(fmt::Error)
        } else {
            Ok(())
        }
    }
}
fn main() {
    let mut s = String::new();
    // After an error the builder writes nothing more.
    assert!(write!(s, "{:?}", [Fails(false), Fails(true), Fails(false)]).is_err());
    assert!(s == "[x, x]");
}
