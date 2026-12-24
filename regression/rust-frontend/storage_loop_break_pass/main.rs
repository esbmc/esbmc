// The `break`s of several iterations share the end of `x`'s scope, not `sum`'s.
fn main() {
    let n = esbmc::any_u8();
    let mut sum = 0u8;
    let total = &raw mut sum;
    let mut i = 0u8;
    while i < 3 {
        i += 1;
        let x = i;
        let p = &raw const x;
        unsafe { *total += *p };
        if i == n {
            break;
        }
    }
    let expected = match n {
        1 => 1,
        2 => 3,
        _ => 6,
    };
    assert!(unsafe { *total } == expected);
}
