use std::fmt;

struct L(&'static str);
impl fmt::Debug for L {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
struct M;
impl fmt::Debug for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entry(&L("a\n"), &L("b\nc")).finish()
    }
}
fn main() {
    let s = format!("{M:#?}");
    assert!(s == "{\n    a\n    : b\n    c,\n}");
}
