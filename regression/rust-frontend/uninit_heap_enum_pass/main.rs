fn main() {
    let v: Vec<Option<u32>> = Vec::with_capacity(2);
    let p = v.as_ptr().cast_mut();
    let k = esbmc::any_usize();
    esbmc::assume(k < 2);
    unsafe {
        p.write(Some(3));
        // Reading a `None` does not need the bytes of the payload.
        p.add(1).write(None);
        if let Some(x) = &*p.add(k) {
            assert!(*x == 3);
        }
    }
}
