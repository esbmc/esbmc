fn main() {
    let a = esbmc::any_u8() as u32;
    let v = vec![a << 16, 0x0102_0304, 7];
    let mut count = 0;
    for x in v.iter() {
        assert!(*x != 7 || count < 2);
        count += 1;
    }
}
