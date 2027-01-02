fn main() {
    let mut text = String::from("a");
    let length = unsafe { (|| text.as_mut_vec().len())() };
    assert!(length == 1);
}
