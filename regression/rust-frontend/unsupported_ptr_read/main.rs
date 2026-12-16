fn main() {
    let x = esbmc::any_u8();
    let v = unsafe { std::ptr::read(&x) };
    assert!(v == x);
}
