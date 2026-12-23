// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

// A struct argument is copied to memory after the arguments before it ran
contract C {
    struct S {
        uint256 p;
        uint8[2] b;
    }
    S s;

    function bump() internal returns (bool) {
        s.b[0] = 7;
        return true;
    }

    function first(bool, S memory v) internal pure returns (uint8) {
        return v.b[0];
    }

    function test() public {
        s.b = [uint8(1), 2];
        assert(first(bump(), s) == 1);
    }
}
