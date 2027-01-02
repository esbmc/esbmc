fn first(pair: (char, ())) -> u32 {
    pair.0 as u32
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF));
    let mut pair = ('a', ());
    unsafe { *(&raw mut pair.0 as *mut u32) = x };
    assert!(first(pair) == x);
}
