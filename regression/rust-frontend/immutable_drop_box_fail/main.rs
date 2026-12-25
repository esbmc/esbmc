fn main() {
    let x = Box::new(1u32);
    let y = Box::new(2u32);
    let p = &raw const x as *mut Box<u32>;
    unsafe { p.write(y) };
    assert!(*x == 2);
}
