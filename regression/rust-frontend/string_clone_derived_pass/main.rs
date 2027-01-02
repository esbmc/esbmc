#[derive(Clone)]
struct Person {
    name: String,
    age: u8,
}
fn twice<T: Clone>(value: &T) -> [T; 2] {
    [value.clone(), value.clone()]
}
fn main() {
    let p = Person {
        name: String::from("ab"),
        age: esbmc::any_u8(),
    };
    let [mut q, r] = twice(&p);
    q.name.remove(0);
    assert!(p.name == "ab" && q.name == "b" && r.name == "ab");
    assert!(q.age == p.age);
}
