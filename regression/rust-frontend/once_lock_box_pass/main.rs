use std::sync::OnceLock;

fn main() {
    let x = esbmc::any_u8();
    let cell = OnceLock::new();
    cell.get_or_init(|| Box::new(x));
    assert!(**cell.get().unwrap() == x);
}
