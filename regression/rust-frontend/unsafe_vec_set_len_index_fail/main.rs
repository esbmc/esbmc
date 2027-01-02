fn main() {
    let a = esbmc::any_u32();
    let mut v: Vec<u32> = Vec::with_capacity(4);
    unsafe {
        v.as_mut_ptr().write(a);
        v.set_len(1);
    }
    assert!(v[0] == a);
    let _ = v[1];
}
