// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint[2] stored;

    function at(uint[2] memory a, uint i) internal pure returns (uint) {
        return a[i];
    }
    function clear(uint[2] memory a) internal pure { a[1] = 0; }
    function any(uint[2] memory a) public pure returns (uint) { return a[1]; }

    function test() public {
        uint[2] memory input;
        input[1] = 0x22;
        assert(at(input, 1) == 0x22);
        stored[1] = 5;
        clear(stored);
        assert(stored[1] == 5);
        clear(input);
        assert(input[1] == 0x22);
    }
}
