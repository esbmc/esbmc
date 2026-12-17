struct Pair {
    a: u8,
    b: u32,
}

fn main() {
    let mut p = Pair { a: 1, b: esbmc::any_u32() };
    let mut q = Pair { a: 2, b: esbmc::any_u32() };
    let (pb, qb) = (p.b, q.b);
    core::mem::swap(&mut p, &mut q);
    assert!(p.a == 2 && q.a == 1 && p.b == qb && q.b == pb);

    let mut array = [1u8, 2, esbmc::any_u8()];
    let last = array[2];
    let (head, tail) = array.split_at_mut(1);
    core::mem::swap(&mut head[0], &mut tail[1]);
    assert!(array[0] == last && array[2] == 1);
}
