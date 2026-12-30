struct Wrapper(*const [u8]);

fn main() {
    let a = [1u8, 2, 3, 4];
    let w = Wrapper(&a);
    let p: *const [u32] = unsafe { std::mem::transmute(w) };
    assert!(p.is_null());
}
