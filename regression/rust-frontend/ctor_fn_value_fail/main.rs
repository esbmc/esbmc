struct Local(u8);

fn main() {
    let x = esbmc::any_u8();
    let l = Some(x).map(Local).unwrap();
    assert!(l.0 != x);
}
