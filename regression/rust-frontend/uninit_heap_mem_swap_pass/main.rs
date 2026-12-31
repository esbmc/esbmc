fn main() {
    let v: Vec<u32> = Vec::with_capacity(2);
    let p = v.as_ptr().cast_mut();
    unsafe {
        p.write(1);
        p.add(1).write(2);
        // Unlike `ptr::swap`, `mem::swap` needs initialised values.
        std::mem::swap(&mut *p, &mut *p.add(1));
        assert!(p.add(1).read() == 1);
    }
}
