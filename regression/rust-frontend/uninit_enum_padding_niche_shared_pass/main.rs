enum Part {
    Whole(bool, u8, u16, u32),
    Half(u16),
}

fn main() {
    let whole = Part::Whole(true, 1, 0x0101, 0x01010101);
    let half = Part::Half(0x0101);
    let Part::Whole(_, _, _, ref word) = whole else { return };
    let start = &raw const whole as *const u8;
    let at = unsafe { (&raw const *word as *const u8).offset_from(start) } as usize;
    let p = &raw const whole as *const u8;
    let v = unsafe { *p.add(at + 3) };
    assert!(v == 1);
    let Part::Half(n) = half else { return };
    assert!(n == 0x0101);
}
