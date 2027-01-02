union Bits {
    int: u32,
    float: f32,
}

fn main() {
    let b = Bits { int: 1 };
    let f = unsafe { b.float };
    assert!(f > 0.0 && f < f32::MIN_POSITIVE);
}
