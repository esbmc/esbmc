fn main() {
    let most = 2;
    assert!(format!("{:.most$}", "abc").len() == 2);
}
