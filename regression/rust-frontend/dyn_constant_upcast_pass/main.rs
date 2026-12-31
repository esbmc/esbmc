// An upcast evaluated by rustc in a constant, and one of a constant at run time.
trait Name {
    fn name(&self) -> u8;
}
trait Size {
    fn size(&self) -> u8;
}
trait Both: Name + Size {}

struct A(u8);
struct B;

impl Name for A {
    fn name(&self) -> u8 {
        self.0
    }
}
impl Size for A {
    fn size(&self) -> u8 {
        self.0 + 1
    }
}
impl Both for A {}
impl Name for B {
    fn name(&self) -> u8 {
        20
    }
}
impl Size for B {
    fn size(&self) -> u8 {
        21
    }
}
impl Both for B {}

const BOTH: [&dyn Both; 2] = [&A(3), &B];
const SIZE: &dyn Size = BOTH[1];

fn main() {
    let i = esbmc::any_bool() as usize;
    let size: &dyn Size = BOTH[i];
    assert!(size.size() == if i == 0 { 4 } else { 21 });
    assert!(size.size() == BOTH[i].name() + 1);
    assert!(SIZE.size() == 21);
}
