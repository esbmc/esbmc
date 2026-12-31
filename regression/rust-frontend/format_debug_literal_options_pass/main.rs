use std::fmt;

struct S;
impl fmt::Debug for S {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("S").field(&format_args!("abc")).finish()
    }
}
fn main() {
    assert!(format!("{S:.1?}") == "S(abc)");
    assert!(format!("{S:<9?}") == "S(abc)");
    assert!(format!("{S:#9.1?}") == "S(\n    abc,\n)");
}
