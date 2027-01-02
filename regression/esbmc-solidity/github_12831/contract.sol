// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract A {
    uint256 internal v = 42;
}

contract C is A {
    uint256 w = 1;

    function test() public view {
        uint256 r = C.w;
        assert(r == 1);
        assert(A.v == 42);
    }
}
