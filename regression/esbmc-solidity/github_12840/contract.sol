// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint public x;

    fallback(bytes calldata input) external returns (bytes memory) {
        x = input.length;
        return "";
    }

    function test() public view { assert(x == 0 || x > 0); }
}
