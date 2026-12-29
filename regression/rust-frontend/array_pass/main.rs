struct Grid {
    cells: [[u8; 2]; 3],
    count: u8,
}

fn total(a: [u8; 3]) -> u8 {
    a[0] + a[1] + a[2]
}

fn bump(mut a: [u8; 3], i: usize) -> [u8; 3] {
    a[i] += 1;
    a
}

fn set(a: &mut [i16; 4], i: usize, v: i16) {
    a[i] = v;
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    esbmc::assume(x < 100 && y < 100);
    let a = [x, y, 7];
    assert!(total(a) == x + y + 7);

    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let b = bump(a, i);
    assert!(a[i] + 1 == b[i]);
    assert!(a[0] == x && a[1] == y);

    let mut c = [-3i16; 4];
    let j = esbmc::any_usize();
    esbmc::assume(j < 4);
    set(&mut c, j, 5);
    assert!(c[j] == 5);
    let k = esbmc::any_usize();
    esbmc::assume(k < 4 && k != j);
    assert!(c[k] == -3);

    let mut g = Grid { cells: [[0; 2]; 3], count: 0 };
    g.cells[i][1] = y;
    g.count += 1;
    let r = &g;
    assert!(r.cells[i][1] == y && r.cells[i][0] == 0 && r.count == 1);

    let [p, _, q] = a;
    assert!(p == x && q == 7);

    let pairs = [(1u8, true), (2, false)];
    assert!(pairs[1].0 == 2 && !pairs[1].1);

    let empty: [u32; 0] = [];
    let copy = empty;
    let _ = copy;
}
