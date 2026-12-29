// Draws the address of `a`: esbmc-oracle: enclosure draws
fn a() {}

fn main() {
    let start = a as *const u8;
    let null = start.wrapping_sub(start as usize);
    assert!(null as usize != 0);
}
