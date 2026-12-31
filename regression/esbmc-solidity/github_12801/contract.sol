// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    struct S { function() external f; }

    function dummy() external {}

    function test() public view {
        function() external g = this.dummy;
        g;
    }
}
