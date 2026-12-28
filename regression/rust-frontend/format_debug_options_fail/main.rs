// Unlike `{}` and `{:?}` of integers, that of text ignores the width.
fn main() {
    assert!(format!("{:5?}|{:<5?}|{:#05?}", "a", 'b', "c") == "\"a\"|'b'  |\"c\"");
}
