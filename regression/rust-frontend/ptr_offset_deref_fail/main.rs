fn main() {
    let a = [esbmc::any_u8(), 2, 3];
    let p = a.as_ptr();
    unsafe {
        // A pointer one past the end may be computed but not read.
        let end = p.add(3);
        assert!(end.offset_from(p) == 3);
        assert!(*end == 0);
    }
}
