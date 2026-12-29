// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function test() public pure {
        uint[][] memory x = new uint[][](3);
        assert(x.length == 2);
    }
}
