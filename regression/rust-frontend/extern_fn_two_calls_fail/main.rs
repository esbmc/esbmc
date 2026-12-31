extern "C" {
    fn next() -> i32;
}

fn main() {
    let first = unsafe { next() };
    let second = unsafe { next() };
    assert!(first == second);
}
