fn poke(x: u32) -> u32 {
    let p = &raw const x as *mut u32;
    unsafe { p.write(x ^ 1) };
    x
}

fn main() {
    let v = esbmc::any_u32();
    assert!(poke(v) == v ^ 1);
}
