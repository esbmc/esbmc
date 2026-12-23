// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

// Assigning to a storage pointer rebinds it, and copies nothing
contract C {
    struct S {
        uint256 p;
        uint8[2] b;
    }
    S s;

    function test() public {
        s.b = [uint8(1), 2];
        (S storage r, ) = (s, 1);
        r.b[0] = 9;
        assert(s.b[0] == 1);
    }
}
