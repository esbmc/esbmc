// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

library L {
    struct S { uint v; }

    modifier plain() { _; }
    modifier twice() { _; _; }
    modifier above(uint k, uint min) {
        if (k <= min) return;
        _;
    }

    function set(S storage s, uint a) internal plain { s.v = a; }
    function add(S storage s, uint a) internal twice { s.v += a; }
    function setAbove(S storage s, uint a) internal above(a, 3) plain { s.v = a; }
    function setBoth(S storage s, S storage t, uint a) internal plain returns (uint) {
        s.v = a;
        t.v = a + 1;
        return a + 2;
    }
    function get(S storage s) internal view plain returns (uint) { return s.v; }

    function setEarly(S storage s, uint a) internal {
        s.v = a;
        if (a > 1) return;
        s.v = 9;
    }
    function next(S storage s) internal returns (uint) { return s.v++; }
}

contract C {
    L.S s;
    L.S t;

    function test() public {
        L.set(s, 2);
        assert(s.v == 2);
        L.add(s, 3);
        assert(s.v == 8);
        L.setAbove(s, 4);
        assert(s.v == 4);
        L.setAbove(s, 1);
        assert(s.v == 4);
        uint r = L.setBoth(s, t, 5);
        assert(r == 7 && s.v == 5 && t.v == 6);
        r = L.get(s);
        assert(r == 5 && s.v == 5);
        L.setEarly(s, 6);
        assert(s.v == 6);
        r = L.next(s);
        assert(r == 6 && s.v == 7);
        r = L.next(s) + L.next(s) + L.next(t);
        assert(r == 21 && s.v == 9 && t.v == 7);
        bool b = s.v == 0 && L.next(s) == 0;
        assert(!b && s.v == 9);
    }
}
