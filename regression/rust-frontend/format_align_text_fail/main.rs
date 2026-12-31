fn main() {
    let letter = 'é';
    assert!(format!("{letter:3}").len() == 3);
}
