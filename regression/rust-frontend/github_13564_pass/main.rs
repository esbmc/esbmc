fn main() {
    let a = 1u8;
    let v = vec![([&a, &a], 0u8)];
    let r = (v[0].0, 0u8);
    assert!(*r.0[1] == 1);
}
