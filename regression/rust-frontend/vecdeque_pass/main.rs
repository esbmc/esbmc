use std::collections::VecDeque;

fn main() {
    let mut d: VecDeque<u8> = VecDeque::with_capacity(2);
    assert!(d.is_empty());
    d.push_back(1);
    d.push_back(2);
    d.push_front(0);
    d.push_back(3);
    d.push_front(9);
    assert!(d.len() == 5);
    assert!(d[0] == 9 && d[1] == 0 && d[2] == 1 && d[3] == 2 && d[4] == 3);
    assert!(d.pop_front() == Some(9));
    assert!(d.pop_back() == Some(3));
    assert!(d.front() == Some(&0));
    assert!(d.back() == Some(&2));
    assert!(d.len() == 3);
    let x = esbmc::any_u8();
    d.push_back(x);
    assert!(d.len() == 4);
    assert!(d[3] == x);
    assert!(d.pop_back() == Some(x));
    assert!(d.pop_front() == Some(0));
    assert!(d.pop_front() == Some(1));
    assert!(d.pop_front() == Some(2));
    assert!(d.pop_front() == None);
    assert!(d.is_empty());
}
