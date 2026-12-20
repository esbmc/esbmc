trait Base {
    fn id(&self) -> u8;
}

trait Mid: Base {
    fn twice(&self) -> u8;
}

struct A;
struct B;

impl Base for A {
    fn id(&self) -> u8 {
        1
    }
}

impl Base for B {
    fn id(&self) -> u8 {
        2
    }
}

impl Mid for A {
    fn twice(&self) -> u8 {
        10
    }
}

impl Mid for B {
    fn twice(&self) -> u8 {
        20
    }
}

fn main() {
    let b = B;
    let m = &b as *const B as *const dyn Mid;
    let up: *const dyn Base = m;
    // B::id is 2; an upcast that kept A's methods would give 1.
    assert!(unsafe { (*up).id() } == 1);
}
