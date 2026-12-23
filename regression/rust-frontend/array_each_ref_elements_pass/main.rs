fn main() {
    let empty: [u32; 0] = [];
    assert!(empty.each_ref().len() == 0);

    let text = ["a", "bcd"];
    let r: [&&str; 2] = text.each_ref();
    assert!(r[0].len() == 1 && r[1].len() == 3);

    let units = [(), ()];
    assert!(*units.each_ref()[1] == ());

    let x = esbmc::any_u32();
    let mut rows = [[0u32, 1], [x, 3]];
    assert!(rows.each_ref()[1][0] == x);
    rows.each_mut()[0][1] = x;
    assert!(rows[0][1] == x && rows[1][1] == 3);
}
