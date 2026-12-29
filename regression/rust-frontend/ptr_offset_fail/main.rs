fn main() {
    let a = [esbmc::any_u32(), 20, 30, 40];
    let p = a.as_ptr();
    unsafe {
        // The distance is 2 elements; a byte count would make this true.
        assert!(p.add(2).offset_from(p) == 8);
    }
}
