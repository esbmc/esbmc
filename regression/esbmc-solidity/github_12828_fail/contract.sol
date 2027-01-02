// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function f() internal view returns (bytes32) { return blockhash(1); }
    function g(uint x) internal pure returns (bytes32) {
        return keccak256(abi.encode(x));
    }

    constructor() {
        bytes32 h = f();
        assert(h == h);
        assert(g(1) == g(1));
        assert(g(1) == g(2));
    }
}
