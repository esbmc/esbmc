// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint[][] a;

    constructor() {
        uint[] storage p = a.push();
        p.push(5);
        assert(a.length == 1);
        assert(a[0][0] == 4);
    }
}
