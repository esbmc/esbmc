// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    bytes data;

    constructor() {
        delete data;
        data.push("f");
        bytes memory other = "g";
        bytes32 h = keccak256(data);
        assert(h == keccak256("f"));
        assert(h == keccak256(other));
    }
}
