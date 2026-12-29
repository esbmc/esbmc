fn main() {
    let v: Vec<u32> = Vec::with_capacity(2);
    let p = v.as_ptr().cast_mut();
    unsafe {
        p.write(1);
        std::ptr::swap(p, p.add(1));
        assert!(p.add(1).read() == 1);
        std::ptr::swap(p, p.add(1));
        assert!(p.read() == 1);
    }
}
