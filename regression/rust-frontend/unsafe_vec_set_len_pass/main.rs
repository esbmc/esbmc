fn main() {
    let a = esbmc::any_u32();
    let b = esbmc::any_u32();
    let mut v: Vec<u32> = Vec::with_capacity(4);
    unsafe {
        let p = v.as_mut_ptr();
        p.write(a);
        p.add(1).write(b);
        v.set_len(2);
    }
    assert!(v.len() == 2);
    assert!(v[0] == a);
    assert!(v[1] == b);
    unsafe {
        v.set_len(1);
    }
    assert!(v.len() == 1);
    assert!(v[0] == a);
}
