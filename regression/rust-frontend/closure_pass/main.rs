fn apply<F: Fn(i32) -> i32>(f: F, x: i32) -> i32 {
    f(x)
}

fn each<F: FnMut(u8)>(mut f: F, a: [u8; 3]) {
    f(a[0]);
    f(a[1]);
    f(a[2]);
}

fn consume<F: FnOnce(i32, i32) -> (i32, bool)>(f: F) -> (i32, bool) {
    f(1, 2)
}

struct P {
    x: i32,
    y: i32,
}

fn main() {
    let k = esbmc::any_i32();
    esbmc::assume(k > -1000 && k < 1000);
    let add = |a: i32, b: i32| a + b + k;
    assert!(add(1, 2) == k + 3);
    let sub = |a: i32, b: i32| a - b;
    assert!(sub(k, 1) == k - 1);
    assert!(apply(|v| v * 2, k) == 2 * k);
    assert!(apply(move |v| v - k, k) == 0);
    let (s, big) = consume(|a, b| (a + b + k, k > 10));
    assert!(s == k + 3 && big == (k > 10));
    let tagged = |a: i32, b: i32| (a + b - k, k < 0);
    let (z, zneg) = tagged(0, 0);
    assert!(z == -k && zneg == (k < 0));
    let (t, neg) = consume(tagged);
    assert!(t == 3 - k && neg == (k < 0));
    let mut sum = 0u32;
    let x = esbmc::any_u8();
    each(|v| sum += v as u32, [x, 1, 2]);
    assert!(sum == x as u32 + 3);
    let mut p = P { x: k, y: 0 };
    let mut shift = |d: i32| {
        p.x += d;
        p.y -= d;
    };
    shift(5);
    shift(-2);
    assert!(p.x == k + 3 && p.y == -3);
    let first = k;
    let second = 5;
    let diff = || first - second;
    assert!(diff() == k - 5);
    let unit = || ();
    unit();
    let flag = esbmc::any_bool();
    let pick = |a: u8, b: u8| if flag { a } else { b };
    assert!(pick(x, 7) == if flag { x } else { 7 });
}
