// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

// An array literal given to a struct constructor is stored in the struct
contract C {
    struct S {
        uint256 p;
        uint8[2] b;
    }

    function set(S memory v) internal pure {
        v.b[0] = 9;
    }

    function test() public pure {
        S memory d = S(0, [uint8(1), 2]);
        set(d);
        assert(d.b[0] == 1);
    }
}
