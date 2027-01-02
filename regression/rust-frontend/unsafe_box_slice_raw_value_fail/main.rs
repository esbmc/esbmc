fn main() {
    let x = esbmc::any_u16();
    let a: Box<[u16]> = Box::new([x, 1]);
    let a = unsafe { Box::from_raw(Box::into_raw(a)) };
    assert!(a[0] != 42);
}
