// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function f(uint i) internal pure returns (uint) { return [1, 2, 3][i]; }

    function test() public pure {
        uint8 a = 7;
        assert([a, 8][0] == 7);
        assert([5][0] == 5);
        assert(f(1) == 2);
    }
}
