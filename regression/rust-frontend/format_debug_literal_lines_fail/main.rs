use std::fmt;

struct Lines;
impl fmt::Debug for Lines {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("L").field(&format_args!("a\nb")).finish()
    }
}
fn main() {
    let s = format!("{Lines:#?}");
    assert!(s == "L(\n    a\nb,\n)");
}
