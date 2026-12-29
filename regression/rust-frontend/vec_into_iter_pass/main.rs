// `for x in v` consumes the vector and visits its element.
fn main() {
    let a = esbmc::any_u8();
    let mut v: Vec<u8> = Vec::new();
    v.push(a);
    let mut seen = 0u32;
    let mut count = 0usize;
    for x in v {
        seen = x as u32;
        count += 1;
    }
    assert!(count == 1);
    assert!(seen == a as u32);
}
