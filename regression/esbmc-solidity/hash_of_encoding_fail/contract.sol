// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    constructor() {
        bytes memory b = abi.encodePacked(uint8(5));
        bytes memory c = abi.encodePacked(uint8(5));
        assert(keccak256(b) == keccak256(c));
        assert(keccak256(b) != keccak256(abi.encodePacked(uint8(5))));
    }
}
