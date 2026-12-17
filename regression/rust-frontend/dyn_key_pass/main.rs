trait G<T> {
    fn get(&self) -> T;
}

struct S1 {
    v: u8,
}

struct S2 {
    v: u16,
}

impl G<u8> for S1 {
    fn get(&self) -> u8 {
        self.v
    }
}

impl G<u16> for S2 {
    fn get(&self) -> u16 {
        self.v
    }
}

trait Tr {
    fn k(&self) -> u8;
    fn depth(&self, next: &dyn Tr, go: bool) -> u8 {
        if go {
            next.depth(next, false) + 1
        } else {
            self.k()
        }
    }
}

struct A;
struct B<T> {
    t: T,
}

impl Tr for A {
    fn k(&self) -> u8 {
        1
    }
}

impl<T: Copy + Into<u8>> Tr for B<T> {
    fn k(&self) -> u8 {
        self.t.into()
    }
}

fn coerce<T: Tr + Sync>(x: &T) -> &(dyn Tr + Sync) {
    x
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u16();
    let a: &dyn G<u8> = &S1 { v: x };
    let b: &dyn G<u16> = &S2 { v: y };
    assert!(a.get() == x && b.get() == y);
    let z = esbmc::any_u8();
    esbmc::assume(z < 200);
    let bt = B { t: z };
    let c = coerce(&A);
    let d = coerce(&bt);
    assert!(c.k() == 1 && d.k() == z);
    assert!(A.depth(&bt, true) == z + 1);
    assert!(bt.depth(&A, false) == z);
}
