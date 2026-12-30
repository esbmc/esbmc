use std::sync::LazyLock;

fn main() {
    let (x, y) = (Box::new(1u8), Box::new(2u8));
    let unused = LazyLock::new(move || *x);
    let used = LazyLock::new(move || Box::new(*y + 1));
    if esbmc::any_bool() {
        assert!(**used == 3);
    }
    drop(unused);
}
