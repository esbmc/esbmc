// The frames of two calls may be the same storage.
fn local(x: u32) -> *const u32 {
    let y = x;
    &raw const y
}

fn main() {
    let p = local(1);
    let q = local(2);
    assert!(p != q);
}
