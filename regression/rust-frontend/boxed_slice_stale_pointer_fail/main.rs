fn read(p: *const u8, i: usize) -> u8 {
    unsafe { *p.add(i) }
}

fn main() {
    let n = esbmc::any_u8();
    let mut v = Vec::with_capacity(4);
    v.push(n);
    let p = v.as_ptr();
    let _b = v.into_boxed_slice();
    let _x = read(p, 0);
}
