// rustc's size of these enums is not the frontend's.
trait Shape {}
impl<T> Shape for T {}

fn main() {
    let _value: Box<dyn Shape> = Box::new(Err::<char, String>(String::from("a")));
    let _slice: Box<[Result<u8, String>]> = Box::new([Ok(1), Err(String::from("b"))]);
}
