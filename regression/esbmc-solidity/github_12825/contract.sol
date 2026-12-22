// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    mapping(uint256 => uint256[5]) m;
    mapping(uint256 => mapping(uint256 => uint256)) n;

    function test(uint256 k) public {
        assert(m[2][1] == 0);
        assert(n[k][1] == 0);
        m[2][1] = 7;
        assert(m[2][1] == 7);
        assert(m[2][0] == 0);
        assert(m[3][1] == 0);
        m[2][1] = 0;
    }
}
