use std::sync::OnceLock;

fn main() {
    let x = esbmc::any_u8() & 63;
    let cell = OnceLock::new();
    cell.get_or_init(|| vec![x, 1, x]);
    let mut sum = 0;
    for v in cell.get().unwrap() {
        sum += *v;
    }
    assert!(sum == 2 * x + 1);
}
