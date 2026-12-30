use std::sync::OnceLock;

fn main() {
    let x = esbmc::any_u8();
    let cell = OnceLock::new();
    if x < 10 {
        cell.set(x).unwrap();
    }
    let v = *cell.get_or_init(|| 10);
    assert!(v <= 10);
    assert!(v == if x < 10 { x } else { 10 });
}
