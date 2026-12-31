// A zero-sized field lies at a multiple of its alignment.
#[repr(C)]
struct Middle {
    a: u8,
    b: [u32; 0],
    c: u8,
}

struct Buffer<const N: usize> {
    len: u8,
    data: [u64; N],
}

impl<const N: usize> Buffer<N> {
    fn fill(&mut self, from: &[u64]) {
        let n = from.len().min(N);
        unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), self.data.as_mut_ptr(), n) };
        self.len = n as u8;
    }
}

fn main() {
    let m = Middle { a: 1, b: [], c: 2 };
    let start = &raw const m as usize;
    assert!(&raw const m.b as usize - start == 4);
    assert!(&raw const m.c as usize - start == 4);
    assert!(m.a == 1 && m.c == 2);
    let mut empty = Buffer::<0> { len: 9, data: [] };
    empty.fill(&[1, 2]);
    assert!(empty.len == 0);
    let mut one = Buffer::<1> { len: 9, data: [0] };
    one.fill(&[1, 2]);
    assert!(one.len == 1 && one.data[0] == 1);
}
