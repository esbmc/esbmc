fn main() {
    let x = esbmc::any_u8();
    let mut v = vec![Box::new(x), Box::new(2)];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    let w = unsafe { Vec::from_raw_parts(p, 2, 2) };
    assert!(*w[0] == x && *w[1] == 2);
}
