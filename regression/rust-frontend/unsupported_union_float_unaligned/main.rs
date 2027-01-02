union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let mut b = Bits { wide: 0 };
    unsafe {
        (&raw mut b.float).write_unaligned(f32::NAN);
        assert!(b.wide != 0);
    }
}
