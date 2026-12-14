use std::cmp::Ordering;

fn main() {
    let x = esbmc::any_u8();
    assert!(x.cmp(&3) != Ordering::Less || x < 3);
}
