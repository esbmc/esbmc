union Bits {
    float: f32,
    wide: u32,
}

struct Wrapper {
    value: f32,
}

fn main() {
    let mut b = Bits { wide: 0 };
    unsafe {
        *(&raw mut b.float).cast::<Wrapper>() = Wrapper { value: f32::NAN };
        assert!(b.wide != 0);
    }
}
