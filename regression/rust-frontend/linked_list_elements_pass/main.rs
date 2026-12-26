use std::collections::LinkedList;
trait Shape {
    fn sides(&self) -> u8;
}
struct Polygon(u8);
impl Shape for Polygon {
    fn sides(&self) -> u8 {
        self.0
    }
}
#[repr(align(32))]
struct Aligned(u8);
fn main() {
    let x = esbmc::any_u8();
    let mut shapes: LinkedList<Box<dyn Shape>> = LinkedList::new();
    shapes.push_back(Box::new(Polygon(x)));
    assert!(shapes.front().unwrap().sides() == x);
    let mut results: LinkedList<Result<char, String>> = LinkedList::new();
    results.push_back(Ok('a'));
    results.push_back(Err(String::from("b")));
    assert!(results.pop_back() == Some(Err(String::from("b"))));
    assert!(results.pop_back() == Some(Ok('a')));
    let nested = LinkedList::from([LinkedList::from([(x, 7u64, true)])]);
    assert!(nested.front().unwrap().front() == Some(&(x, 7, true)));
    let mut aligned = LinkedList::new();
    aligned.push_back(Aligned(x));
    let element = &raw const *aligned.front().unwrap();
    assert!(element as usize % 32 == 0);
    assert!(aligned.pop_back().unwrap().0 == x);
}
