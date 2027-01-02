fn read(p: *const u8, i: usize) -> u8 {
    unsafe { *p.add(i) }
}

fn main() {
    let n = esbmc::any_u8();
    let mut v = Vec::with_capacity(4);
    v.push(n);
    v.push(2);
    let b = v.into_boxed_slice();
    assert!(read(b.as_ptr(), 0) == n && read(b.as_ptr(), 1) == 2);
}
