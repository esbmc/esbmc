fn main() {
    let v = vec![9u8, 9];
    let c: Vec<Option<bool>> = v.into_iter().map(|x| Some(x == 0)).collect();
    assert!(c[0] == Some(false));
    assert!(c[1] == Some(true));
}
