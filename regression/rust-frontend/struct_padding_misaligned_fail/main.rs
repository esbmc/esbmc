#[derive(Clone, Copy)]
struct P {
    a: u8,
    b: u32,
}

fn main() {
    let s = [P { a: esbmc::any_u8(), b: esbmc::any_u32() }; 2];
    // The padded second element starts at offset 8, so 5 is inside the first.
    let p = (&raw const s[0] as *const u8).wrapping_add(5) as *const u32;
    let _v = unsafe { *p };
}
