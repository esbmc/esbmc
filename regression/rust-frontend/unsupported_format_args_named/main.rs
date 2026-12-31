use std::fmt;

fn from_str(_: &'static str) -> fmt::Arguments<'static> {
    format_args!("other")
}
struct S;
impl fmt::Debug for S {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("S").field(&from_str("a")).finish()
    }
}
fn main() {
    let s = format!("{S:?}");
    assert!(s == "S(a)");
}
