// The second box may be allocated where the first one was.
fn main() {
    let a = Box::new(1u32);
    let p: *const u32 = &*a;
    drop(a);
    let b = Box::new(2u32);
    let q: *const u32 = &*b;
    assert!(p != q);
}
