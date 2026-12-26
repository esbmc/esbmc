trait Shape {}
impl<T> Shape for T {}

fn main() {
    let value: Box<dyn Shape> = Box::new(Err::<char, String>(String::from("a")));
    std::mem::forget(value);
}
