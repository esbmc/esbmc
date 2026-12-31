fn main() {
    let x = 1u8;
    let p = [&raw const x, std::ptr::null()];
    let r: [&u8; 2] = unsafe { std::mem::transmute(p) };
    assert!(*r[0] == 1);
}
