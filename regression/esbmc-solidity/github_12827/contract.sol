// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

// A struct in memory starts with its fixed-size array members zeroed
contract C {
    struct S {
        uint256 p;
        uint8[2] b;
    }
    struct T {
        S one;
        S[2] two;
    }

    function local() public pure {
        S memory d;
        assert(d.b[1] == 0);
        d.b[1] = 4;
        assert(d.b[0] == 0 && d.b[1] == 4);
    }

    function make() internal pure returns (S memory r) {
        r.b[1] = 5;
    }

    function returned() public pure {
        S memory d = make();
        assert(d.b[0] == 0 && d.b[1] == 5);
    }

    function nested() public pure {
        T memory t;
        t.one.b[0] = 1;
        t.two[1].b[0] = 2;
        assert(t.one.b[0] == 1 && t.one.b[1] == 0);
        assert(t.two[0].b[0] == 0 && t.two[1].b[0] == 2);
    }

    function literal() public pure {
        S[] memory m = new S[](2);
        m[1] = S(0, [uint8(1), 2]);
        assert(m[1].b[1] == 2);
    }
}
