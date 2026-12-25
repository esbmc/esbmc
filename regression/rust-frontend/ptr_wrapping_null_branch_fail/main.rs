fn main() {
    let a = [esbmc::any_u32(), 2];
    let p = a.as_ptr();
    let n = if esbmc::any_bool() { p.addr() / 4 } else { 0 };
    if p.wrapping_sub(n).is_null() {
        assert!(a[0] != 9);
    }
}
