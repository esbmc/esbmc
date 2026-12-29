// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint) a;
    mapping(uint => uint) b;
    function pick() internal view returns (mapping(uint => uint) storage) { return b; }
    function test() public {
        mapping(uint => uint) storage m = pick();
        m[1] = 7;
        assert(b[1] == 7);
        assert(a[1] == 0);
    }
}
