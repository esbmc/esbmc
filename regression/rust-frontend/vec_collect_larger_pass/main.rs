fn main() {
    let v = vec![9u8, 0];
    let c: Vec<Option<bool>> = v.into_iter().map(|x| Some(x == 0)).collect();
    assert!(c[0] == Some(false));
    assert!(c[1] == Some(true));
    let n: Vec<u8> = c.into_iter().map(|x| x.is_some() as u8).collect();
    assert!(n[0] == 1 && n[1] == 1);
}
