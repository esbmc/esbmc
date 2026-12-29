use std::fmt;

struct Stop;
impl fmt::Display for Stop {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        esbmc::assume(false);
        Ok(())
    }
}
fn main() {
    // The width is checked before any argument is formatted.
    let width = 65536;
    let _ = format!("{}{:2$}", Stop, 7, width);
}
