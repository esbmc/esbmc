// Moving a value without drop glue out of a box, then freeing the box.
struct Token(u8);

fn main() {
    let b = Box::new(Token(esbmc::any_u8()));
    let t = *b;
    assert!(t.0 != 3);
}
