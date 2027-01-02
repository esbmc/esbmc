union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let mut b = Bits { wide: 0 };
    let mut nan = [f32::NAN];
    unsafe {
        std::slice::from_mut(&mut b.float).swap_with_slice(&mut nan);
        assert!(b.wide != 0);
    }
}
