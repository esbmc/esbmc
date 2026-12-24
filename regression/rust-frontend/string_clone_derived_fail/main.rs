#[derive(Clone)]
struct Person {
    name: String,
    age: u8,
}
fn main() {
    let p = Person {
        name: String::from("ab"),
        age: esbmc::any_u8(),
    };
    let mut q = p.clone();
    if q.age == 200 {
        q.name.push('c');
    }
    assert!(q.name.len() == p.name.len());
}
