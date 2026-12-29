fn main() {
    let a = [esbmc::any_u8(), 5, 9];
    let mut last = 0u8;
    for v in a.iter().rev() {
        last = *v;
    }
    assert!(last != 3, "reversed iteration ends at the first element");
}
