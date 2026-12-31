use std::fmt;

struct Lines;
impl fmt::Debug for Lines {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entry(&format_args!("k"), &format_args!("a\nb"))
            .entry(&format_args!(""), &format_args!("{{}}"))
            .finish()
    }
}
fn main() {
    assert!(format!("{Lines:?}") == "{k: a\nb, : {}}");
    assert!(format!("{Lines:#?}") == "{\n    k: a\n    b,\n    : {},\n}");
}
