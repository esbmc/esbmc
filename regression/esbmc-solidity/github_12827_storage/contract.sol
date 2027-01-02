// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

// A struct copied between storage and memory does not share its array members
contract C {
    struct S {
        uint256 p;
        uint8[2] b;
    }
    struct T {
        S one;
    }
    S s;
    S[] list;
    uint8[2] z;
    uint256 q;

    function to_storage() public {
        S memory d;
        s = d;
        d.b[0] = 9;
        assert(s.b[0] == 0);
    }

    function push() public {
        S memory d;
        list.push(d);
        d.b[0] = 9;
        assert(list[list.length - 1].b[0] == 0);
    }

    function to_memory() public {
        s = S(0, [uint8(1), 2]);
        S memory d = s;
        d.b[0] = 9;
        d = s;
        d.b[1] = 9;
        assert(s.b[0] == 1 && s.b[1] == 2);
    }

    function set(S memory v) internal pure {
        v.b[0] = 9;
    }

    function argument() public {
        s = S(0, [uint8(1), 2]);
        set(s);
        assert(s.b[0] == 1);
    }

    function get() internal view returns (S memory) {
        return s;
    }

    function get_pair() internal view returns (S memory, uint256) {
        return (s, 1);
    }

    function returned() public {
        s = S(0, [uint8(1), 2]);
        S memory d = get();
        d.b[0] = 9;
        (S memory e, ) = get_pair();
        e.b[1] = 9;
        assert(s.b[0] == 1 && s.b[1] == 2);
    }

    function tuple() public {
        S memory d;
        (s, q) = (d, 1);
        d.b[0] = 9;
        assert(s.b[0] == 0);
    }

    function constructed() public {
        z[0] = 3;
        S memory d = S(0, z);
        d.b[0] = 9;
        assert(z[0] == 3);
        s = d;
        T memory t = T(s);
        t.one.b[0] = 4;
        assert(s.b[0] == 9);
    }
}
