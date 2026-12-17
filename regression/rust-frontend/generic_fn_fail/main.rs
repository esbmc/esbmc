fn head<T: Copy>(a: [T; 2]) -> T {
    a[0]
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_i8();
    assert!(head([x, 0]) as i32 >= 0);
    // Holds for an unsigned head; fails once the i8 instance is lowered with
    // its own signedness.
    assert!(head([y, 0]) as i32 >= 0);
}
