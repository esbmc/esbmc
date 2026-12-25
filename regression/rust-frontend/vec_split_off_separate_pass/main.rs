fn main() {
    let x = esbmc::any_u8();
    let mut v = vec![Box::new(1), Box::new(2)];
    let mut tail = v.split_off(1);
    tail.push(Box::new(x));
    v.push(Box::new(4));
    *tail[0] = 5;
    assert!(*v[0] == 1 && *v[1] == 4);
    assert!(*tail[0] == 5 && *tail[1] == x);
}
