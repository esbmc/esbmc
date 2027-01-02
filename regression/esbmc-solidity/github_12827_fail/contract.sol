// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

// Structs in memory are references, so a copy shares the array member
contract C {
    struct S {
        uint256 p;
        uint8[2] b;
    }

    function test() public pure {
        S memory d;
        S memory e = d;
        e.b[0] = 9;
        assert(d.b[0] == 0);
    }
}
