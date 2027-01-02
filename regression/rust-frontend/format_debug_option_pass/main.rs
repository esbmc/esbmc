fn main() {
    let r: Result<u8, bool> = Err(false);
    let s = format!("{:?} {:?} {r:?}", Some(3), None::<u8>);
    assert!(s == "Some(3) None Err(false)");
}
