fn main() {
    let c = char::from(esbmc::any_u8());
    assert!(c.escape_debug().count() > 0);
}
