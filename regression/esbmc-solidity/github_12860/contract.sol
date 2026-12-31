// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function f() internal pure returns (uint) {}
    function g(bool b) internal pure returns (uint) { if (b) return 3; }

    function test() public pure {
        assert(f() == 0);
        assert(g(true) == 3);
        assert(g(false) == 0);
    }
}
