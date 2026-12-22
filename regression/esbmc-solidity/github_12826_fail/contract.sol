// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function test(bytes4 y) public pure {
        assert(y.length == 4);
        assert(y != 0x12345678);
    }
}
