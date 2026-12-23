fn main() {
    let x = esbmc::any_u32();
    let p = Box::into_raw(Box::new(x));
    let b = unsafe { (|| Box::from_raw(p))() };
    assert!(*b == x);
}
