fn count(x: u8) -> u32 {
    let mut n = 0;
    let mut i = 0;
    while i < 8 {
        n += ((x >> i) & 1) as u32;
        i += 1;
    }
    n
}

fn main() {
    let x = esbmc::any_u8();
    assert!(x.count_ones() == count(x));
    assert!(x.count_zeros() == 8 - count(x));
    assert!(x.reverse_bits().reverse_bits() == x);
    assert!(x.reverse_bits().count_ones() == x.count_ones());
    assert!(x.swap_bytes() == x);
    let n = esbmc::any_u8();
    assert!(x.rotate_left(n as u32).rotate_right(n as u32) == x);
    assert!(x.rotate_left(n as u32).count_ones() == x.count_ones());
    let y = esbmc::any_u16();
    assert!(y.swap_bytes() == (y >> 8) | (y << 8));
    assert!(y.swap_bytes().swap_bytes() == y);
    let z = esbmc::any_i8();
    assert!(z.count_ones() + z.count_zeros() == 8);
    assert!(z.rotate_left(8) == z);
    assert!(z.swap_bytes() == z);
}
