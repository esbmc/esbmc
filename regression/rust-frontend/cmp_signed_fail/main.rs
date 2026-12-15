use std::cmp::Ordering;

fn main() {
    let x = esbmc::any_i8();
    if x.cmp(&0) == Ordering::Less {
        assert!(x >= -100);
    }
}
