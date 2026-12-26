// Without `unsafe` code the tag stays a constant, so the loop ends in plain BMC.
enum E {
    A(u32, char),
    B(u8),
    C,
}

fn main() {
    let mut e = E::B(3);
    let mut n = 0;
    while let E::B(k) = e {
        n += 1;
        e = if k == 0 { E::C } else { E::B(k - 1) };
    }
    assert!(n == 5);
    let _ = E::A(1, 'x');
}
