// Rust leaves open whether two functions have different addresses.
struct Handler {
    run: fn(),
}

fn a() {}

fn b() {}

fn main() {
    let (f, g) = (Handler { run: a }, Handler { run: b });
    let p = unsafe { *(&raw const f).cast::<usize>() };
    let q = unsafe { *(&raw const g).cast::<usize>() };
    assert!(p != q);
}
