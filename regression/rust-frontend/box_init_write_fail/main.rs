fn main() {
    let x = esbmc::any_i64();
    let b = Box::<i64>::new_uninit();
    let b = Box::write(b, x);
    assert!(*b != x);
}
