fn main() {
    let s = format!("{:?} {:?}", (1, true), (2,));
    assert!(s == "(1, true) (2,)");
}
