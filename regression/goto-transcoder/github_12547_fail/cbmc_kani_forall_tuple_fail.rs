// github #12547: Z3 returned a quantified term for the asserted value
#[kani::proof]
fn quantifier_tuple_of_reads_fail() {
    let buf: [u8; 5] = [0; 5];
    let p = buf.as_ptr();
    let ordered = kani::forall!(|i in (0, 4)| unsafe {
        let pair = (*p.wrapping_add(i), *p.wrapping_add(i + 1));
        pair.0 < pair.1
    });
    assert!(ordered);
}
